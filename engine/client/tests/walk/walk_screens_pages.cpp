// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Models, Agents and Settings pages: the list and its filters, search and sort, the messages of Enter, the four
// agents and their fields, and every group of the settings
#include <string>

#include "client/tests/walk/walk_screens.h"
#include "client/views/text.h"
#include "core/catalog.h"

namespace tona::walk {

using namespace tona::client;

namespace {

using Section = ModelRow::Section;

// Moves the cursor of the Models page to the first row of `section` with the keys of a person
bool goto_section(UiState& s, Section section) {
    for (int i = 0; i < 200; i++) {
        const std::vector<ModelRow> rows = model_rows(s);
        const ModelRow* row = selected_model(s, rows);
        if (row && row->section == section && !(section == Section::Installed && row->loaded)) return true;
        press(s, kDown);
    }
    return false;
}

UiState models(const World& w, const std::string& keys = "") {
    UiState s = w.running();
    press(s, "2");
    press(s, keys);
    return s;
}

// The offer data has no task without a model now; the "Coming to Tona" section is shown with one that is announced
void add_coming_task(UiState& s) {
    s.offer.tasks.push_back({"speech", "Speech", true});
    ModelCard c;
    c.name = "Speech", c.coming = true, c.note = "Speech is coming in a later release.", c.tasks = {"speech"};
    s.offer.cards.push_back(c);
}

UiState models_at(const World& w, Section section, const std::string& keys = "") {
    UiState s = models(w);
    if (section == Section::Coming) add_coming_task(s);
    goto_section(s, section);
    press(s, keys);
    return s;
}

// A Mac with 32 GB: the offer of its class, one memory for CPU and GPU (the working set of the GPU is about 3/4 of it)
UiState mac(const World& w, const std::string& keys = "") {
    UiState s = w.running();
    s.offer.fits_by_class = true, s.ram_total_gb = 32, s.vram_total_gb = 24;
    press(s, "2");
    press(s, keys);
    return s;
}

// The cursor on the first audio model of the offer, which is on the disk
UiState audio(const World& w, const std::string& keys = "") {
    UiState s = models(w);
    for (const ModelCard& c : s.offer.cards)
        if (install::is_audio_model(c.id)) {
            for (install::ModelInfo& m : s.catalog) m.present = m.present || m.id == c.id;
            s.list.cursor_id = c.id;
            break;
        }
    press(s, keys);
    return s;
}

UiState agents(const World& w, const std::string& keys = "") {
    UiState s = w.running();
    press(s, "3");
    press(s, keys);
    return s;
}

// Two models on the disk where the loaded one is weaker in a language the other is strong in: the page suggests the
// switch. Any such pair of the offer will do.
// Puts the pair on the disk with `a` loaded and the languages set; true when the page then suggests the switch.
bool try_pair(UiState& s, const ModelCard& a, const ModelCard& b, const std::string& language) {
    for (install::ModelInfo& m : s.catalog) m.present = m.id == a.id || m.id == b.id;
    for (const install::ModelInfo& m : s.catalog)
        if (m.id == a.id) s.loaded_id = a.id, s.server.model_file = m.first_file;
    s.languages = {{language, 0.9}};
    return suggest_model(s) != nullptr;
}

UiState agents_with_suggestion(const World& w) {
    UiState s = agents(w);
    for (const ModelCard& a : s.offer.cards)
        for (const ModelCard& b : s.offer.cards)
            for (const std::string& language : b.strong) {
                if (a.id.empty() || b.id.empty() || a.id == b.id || card_strong_in(a, language)) continue;
                if (try_pair(s, a, b, language)) return s;
            }
    return s;
}

UiState settings(const World& w, size_t group, const std::string& keys = "") {
    UiState s = w.running();
    press(s, "4");
    for (size_t i = 0; i < group; i++) press(s, kTab);
    press(s, keys);
    return s;
}

std::vector<Screen> models_screens() {
    return {
        {"models/list", [](const World& w) { return models(w); }},
        {"models/list-second", [](const World& w) { return models(w, kDown); }},
        {"models/list-end", [](const World& w) { return models(w, kEnd); }},
        {"models/filter-task", [](const World& w) { return models(w, "f"); }},
        {"models/filter-language", [](const World& w) { return models(w, "t"); }},
        {"models/filter-all-sizes", [](const World& w) { return models(w, "m"); }},
        {"models/sort", [](const World& w) { return models(w, "s"); }},
        {"models/search-open", [](const World& w) { return models(w, "/"); }},
        {"models/search-text", [](const World& w) { return models(w, "/qwen"); }},
        {"models/search-none", [](const World& w) { return models(w, "/zzzzqq"); }},
        {"models/search-none-enter",
         [](const World& w) { return models(w, std::string("/zzzzqq") + kEnter + kEnter); }},
        {"models/search-kept", [](const World& w) { return models(w, std::string("/qwen") + kEnter); }},
        {"models/on-disk", [](const World& w) { return models_at(w, Section::Installed); }},
        {"models/to-download", [](const World& w) { return models_at(w, Section::ToDownload); }},
        {"models/coming", [](const World& w) { return models_at(w, Section::Coming); }},
        {"models/audio", [](const World& w) { return audio(w); }},
        {"models/message-audio", [](const World& w) { return audio(w, kEnter); }},
        {"models/mac-list", [](const World& w) { return mac(w); }},
        {"models/mac-list-second", [](const World& w) { return mac(w, kDown); }},
        {"models/mac-all-sizes", [](const World& w) { return mac(w, "m"); }},
        {"models/message-loaded", [](const World& w) { return models(w, kEnter); }},
        {"models/message-download-first", [](const World& w) { return models_at(w, Section::ToDownload, kEnter); }},
        {"models/message-coming", [](const World& w) { return models_at(w, Section::Coming, kEnter); }},
        {"models/message-cannot-remove", [](const World& w) { return models(w, "x"); }},
        {"models/switching",
         [](const World& w) {
             UiState s = models(w);
             s.switching_from = w.loaded_id, s.switching_to = w.other_id;
             s.server = parse_status(w.status("status-loading.json"), true, "");
             return s;
         }},
        {"models/remote",
         [](const World& w) {
             UiState s = w.running();
             s.local = false;
             press(s, "2");
             return s;
         }},
    };
}

std::vector<Screen> agents_screens() {
    return {
        {"agents/claude", [](const World& w) { return agents(w); }},
        {"agents/junie", [](const World& w) { return agents(w, kRight); }},
        {"agents/opencode", [](const World& w) { return agents(w, std::string(kRight) + kRight); }},
        {"agents/pi", [](const World& w) { return agents(w, std::string(kRight) + kRight + kRight); }},
        {"agents/not-installed",
         [](const World& w) {
             UiState s = w.running();
             s.agents.installed = {true, false, true, true};
             press(s, "3");
             press(s, kRight);
             return s;
         }},
        {"agents/not-installed-enter",
         [](const World& w) {
             UiState s = w.running();
             s.agents.installed = {true, false, true, true};
             press(s, "3");
             press(s, std::string(kRight) + kEnter);
             return s;
         }},
        {"agents/project-field", [](const World& w) { return agents(w, kTab); }},
        {"agents/project-typed", [](const World& w) { return agents(w, std::string(kTab) + "/code/x"); }},
        {"agents/project-empty",
         [](const World& w) {
             UiState s = agents(w, kTab);
             s.agents.project.clear();
             return s;
         }},
        {"agents/model-field", [](const World& w) { return agents(w, std::string(kTab) + kTab); }},
        {"agents/tools-field", [](const World& w) { return agents(w, std::string(kTab) + kTab + kTab); }},
        {"agents/tools-lean", [](const World& w) { return agents(w, std::string(kTab) + kTab + kTab + " "); }},
        {"agents/effort-high",
         [](const World& w) { return agents(w, std::string(kTab) + kTab + kTab + kTab + kRight); }},
        {"agents/suggestion", [](const World& w) { return agents_with_suggestion(w); }},
        {"agents/no-model",
         [](const World& w) {
             UiState s = w.down("");
             press(s, "3");
             return s;
         }},
        {"agents/key-shown", [](const World& w) { return agents(w, "v"); }},
        {"agents/idle",
         [](const World& w) {
             UiState s = w.running("status-idle.json");
             press(s, "3");
             return s;
         }},
        {"agents/remote",
         [](const World& w) {
             UiState s = w.running();
             s.local = false;
             press(s, "3");
             return s;
         }},
    };
}

std::vector<Screen> settings_screens() {
    std::vector<Screen> out;
    for (size_t g = 0; g < setting_groups().size(); g++) {
        out.emplace_back("settings/group-" + std::to_string(g + 1), [g](const World& w) { return settings(w, g); });
        out.emplace_back("settings/group-" + std::to_string(g + 1) + "-row-2",
                         [g](const World& w) { return settings(w, g, kDown); });
    }
    out.emplace_back("settings/port-typing", [](const World& w) { return settings(w, 2, std::string(kDown) + "86"); });
    out.emplace_back("settings/changed", [](const World& w) { return settings(w, 0, kRight); });
    out.emplace_back("settings/saved", [](const World& w) {
        UiState s = settings(w, 0, kRight);
        s.settings.dirty = false, s.settings.saved = SettingsForm::Saved::Saved, s.message = tr("msg_saved");
        return s;
    });
    out.emplace_back("settings/applied", [](const World& w) {  // the restart has carried the saved change out
        UiState s = settings(w, 0, kRight);
        s.settings.dirty = false, s.settings.saved = SettingsForm::Saved::Applied;
        return s;
    });
    out.emplace_back("settings/old-config",  // limits of 0 from a config that predates them
                     [](const World& w) {
                         UiState s = settings(w, 0);
                         s.config.s.ram_gb = 0, s.config.s.vram_gb = 0;
                         return s;
                     });
    out.emplace_back("settings/key-shown", [](const World& w) { return settings(w, 0, "v"); });
    out.emplace_back("settings/remote", [](const World& w) {
        UiState s = w.running();
        s.local = false;
        press(s, "4");
        return s;
    });
    return out;
}

}  // namespace

std::vector<Screen> page_screens() {
    std::vector<Screen> out;
    for (auto part : {models_screens(), agents_screens(), settings_screens()})
        for (Screen& screen : part) out.push_back(std::move(screen));
    return out;
}

}  // namespace tona::walk
