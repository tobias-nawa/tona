// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Models and Settings pages: the list and its filters, search and sort, the messages of Enter, and every group of
// the settings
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

UiState settings(const World& w, const std::string& keys = "") {
    UiState s = w.running();
    // A fixed plan, so the screens read the same on every machine
    s.config.planner = [](const tona::install::Settings&, double) { return AutoPlan{46, 14.5, true}; };
    s.config.s.ram_gb = 46, s.config.s.vram_gb = 14.5, s.config.s.ctx_auto = true;
    press(s, "3");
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

std::vector<Screen> settings_screens() {
    const std::string open =
        std::string(kDown) + kDown + kDown + kDown + kDown + kDown + kEnter;  // the Advanced header
    std::vector<Screen> out;
    out.emplace_back("settings/page", [](const World& w) { return settings(w); });
    out.emplace_back("settings/room-second", [](const World& w) { return settings(w, kDown); });
    out.emplace_back("settings/close", [](const World& w) { return settings(w, std::string(kDown) + kDown + kDown); });
    out.emplace_back("settings/advanced", [open](const World& w) { return settings(w, open); });
    out.emplace_back("settings/advanced-memory", [open](const World& w) { return settings(w, open + kDown); });
    out.emplace_back("settings/advanced-end", [open](const World& w) {
        std::string downs;
        for (int i = 0; i < 7; i++) downs += kDown;
        return settings(w, open + downs);
    });
    out.emplace_back("settings/custom-limit", [open](const World& w) { return settings(w, open + kDown + kRight); });
    out.emplace_back("settings/port-typing", [open](const World& w) {
        return settings(w, open + kDown + kDown + kDown + kDown + kDown + kDown + "86");
    });
    out.emplace_back("settings/custom-room", [](const World& w) {
        UiState s = settings(w);
        set_value(s.config, "use", "server");
        return s;
    });
    out.emplace_back("settings/changed", [](const World& w) { return settings(w, kDown + std::string(kEnter)); });
    out.emplace_back("settings/saved", [](const World& w) {
        UiState s = settings(w, kDown + std::string(kEnter));
        s.settings.dirty = false, s.settings.saved = SettingsForm::Saved::Saved, s.message = tr("msg_saved");
        return s;
    });
    out.emplace_back("settings/waiting", [](const World& w) {  // saved; the restart waits for the server to be idle
        UiState s = settings(w, kDown + std::string(kEnter));
        s.settings.dirty = false, s.settings.saved = SettingsForm::Saved::Waiting, s.message = tr("msg_saved");
        return s;
    });
    out.emplace_back("settings/applied", [](const World& w) {  // the restart has carried the saved change out
        UiState s = settings(w, kDown + std::string(kEnter));
        s.settings.dirty = false, s.settings.saved = SettingsForm::Saved::Applied;
        return s;
    });
    out.emplace_back("settings/old-config",  // limits of 0 from a config that predates them
                     [open](const World& w) {
                         UiState s = settings(w, open);
                         s.config.s.ram_gb = 0, s.config.s.vram_gb = 0;
                         return s;
                     });
    out.emplace_back("settings/key-shown", [](const World& w) { return settings(w, "v"); });
    out.emplace_back("settings/remote", [](const World& w) {
        UiState s = w.running();
        s.local = false;
        press(s, "3");
        return s;
    });
    return out;
}

}  // namespace

std::vector<Screen> page_screens() {
    std::vector<Screen> out;
    for (auto part : {models_screens(), settings_screens()})
        for (Screen& screen : part) out.push_back(std::move(screen));
    return out;
}

}  // namespace tona::walk
