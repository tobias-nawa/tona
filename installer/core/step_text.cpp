// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The step titles are English identifiers of the plan (--print, --json, the tests); the pages show them with the model
// names of the model page.
#include <algorithm>
#include <format>

#include "core/catalog.h"
#include "core/describe.h"
#include "core/space.h"
#include "core/sys.h"

namespace tona::install {

namespace {

struct Text {
    const char* prefix;
    const char* en;
};

// A title that starts with `prefix`; where the prefix ends with a space, the rest of the title (a folder) follows the
// text
constexpr Text TEXTS[] = {
    {"Fetch and verify ROCm", "Download and verify the ROCm toolchain (~7 GB, no root)"},
    {"Metal toolchain", "Download the Metal toolchain for the kernels (~700 MB)"},
    {"Write settings to work/tona.conf", "Write the settings"},
    {"Build the engine", "Build the engine"},
    {"Trial run", "Trial run: start the server, measure the speed (~2 min), stop it"},
    {"Set up the service", "Set up the service (starts at login)"},
    {"Command tona in", "Command tona in ~/.local/bin"},
    {"Desktop app launcher (tona)", "Desktop app launcher (tona)"},
    {"API key", "API key"},
    {"Save your settings", "Save your settings"},
    {"Install the background service (starts", "Install the background service (starts now and at every login)"},
    {"Install the background service", "Install the background service (does not start at login)"},
    {"Start the server at every login", "Start the server at every login (and now)"},
    {"Start the background helper at every login",
     "Start the background helper at every login (schedules, reminders, and phone app)"},
    {"No background helper", "No background helper at login"},
    {"Update checks: on", "Update checks: on, once a day"},
    {"Update checks: off", "Update checks: off"},
    {"Fetch the signed release", "Download, verify and install the signed release"},
};

// "Fetch and verify [model|drafter] <id> [(SHA-256)]" and "Expert profile <id>": the id, else empty
std::string id_after(const std::string& title, const std::string& prefix) {
    if (!title.starts_with(prefix)) return {};
    std::string id = title.substr(prefix.size());
    if (const size_t p = id.find(" ("); p != std::string::npos) id.resize(p);
    return id;
}

std::string model_label(const std::string& id, bool with_size) {
    const offer::ModelCard* c = offer::model_card(id);
    if (!c) {
        const CatalogEntry* e = find_entry(id);
        if (e && e->kind == "mmproj") {
            for (const CatalogEntry& parent : embedded_catalog())
                if (parent.mmproj == id) {
                    c = offer::model_card(parent.id);
                    break;
                }
            if (c)
                return with_size ? std::format("{} · {}", c->name, size_text(static_cast<double>(entry_bytes(id))))
                                 : c->name;
        }
        return id;
    }
    return with_size ? std::format("{} · {}", c->name, size_text(static_cast<double>(entry_bytes(c->id)))) : c->name;
}

std::string fetch_step_text(const std::string& id, const std::string& models_dir) {
    const bool model = offer::model_card(id) != nullptr;
    if (models_dir.empty()) {
        const CatalogEntry* e = find_entry(id);
        const char* role = model                        ? "Download and verify: "
                           : (e && e->kind == "mmproj") ? "Download and verify the vision tower: "
                                                        : "Download and verify the drafter: ";
        return std::string(role) + model_label(id, true);
    }
    if (!model) return "";
    const bool here = model_split(id, models_dir).download == 0;
    return std::string(here ? "Verify: " : "Download and verify: ") + offer::model_card(id)->name + " · " +
           size_text(static_cast<double>(model_bytes(id))) + (here ? " (already here)" : "");
}

}  // namespace

std::string step_text(const Step& st, const std::string& models_dir) {
    const auto* t =
        std::find_if(std::begin(TEXTS), std::end(TEXTS), [&](const Text& x) { return st.title.starts_with(x.prefix); });
    if (t != std::end(TEXTS)) {
        const std::string prefix = t->prefix;
        return std::string(t->en) + (prefix.ends_with(' ') ? short_path(st.title.substr(prefix.size())) : "");
    }
    for (const std::string prefix : {"Fetch and verify vision tower ", "Fetch and verify model ", "Fetch and verify "})
        if (const std::string id = id_after(st.title, prefix); !id.empty()) return fetch_step_text(id, models_dir);
    if (const std::string id = id_after(st.title, "Expert profile "); !id.empty())
        return std::string("Expert profile: ") + model_label(id, false);
    return st.title;
}

}  // namespace tona::install
