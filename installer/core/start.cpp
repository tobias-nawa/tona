// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/start.h"

#include <filesystem>
#include <utility>

#include "core/autostart.h"
#include "core/catalog.h"
#include "core/config.h"
#include "core/context_plan.h"
#include "core/exit_codes.h"
#include "core/port.h"
#include "core/room.h"
#include "core/setup/recommend.h"
#include "core/sys.h"
#include "update/state.h"

namespace fs = std::filesystem;

namespace tona::install {

std::string models_dir_of(const Target& t) {
    return t.release ? t.models_dir : (fs::path(t.repo) / "work/models").string();
}

namespace {

Settings with_conf(const Settings& rec, const Target& t, const Options& o, bool& had_conf) {
    had_conf = false;
    if (!o.conf.empty()) return had_conf = true, load(o.conf, rec);
    const std::string path = t.release ? t.conf_file : conf_path(t.repo);
    std::error_code ec;
    if (!path.empty() && fs::exists(path, ec)) return had_conf = true, load(path, rec);
    return rec;
}

bool choose(const Options& o, const Start& st, bool interactive, Selection& sel, FlowError& err) {
    // A platform whose model is not in the offer data (the Mac, today) keeps what its module recommends
    if (!o.names_something() && resolve_model(st.recommended.model).empty()) return sel = {}, true;
    if (o.names_something()) return selection_from_names(o.named, st.match.budget, sel, err);
    if (st.had_conf) {
        sel = selection_from_settings(st.settings, st.match.budget);
        return true;
    }
    sel = default_selection(st.match.budget);
    if (interactive && contains(sel.tasks, "knowledge"))
        sel.knowledge_languages = default_spoken_languages(system_locale());
    return true;
}

// Preserves existing release autostart and update-check preferences before CLI flags override them
void load_release_state(const Target& t, bool had_conf, Settings& s) {
    if (!t.release) return;
    if (had_conf) s.service = autostart_on(t.macos);
    if (t.root.empty()) return;
    const update::Layout layout{t.root};
    std::error_code ec;
    if (!fs::exists(layout.state(), ec) || ec) return;
    // Only an answer is kept. The state of an install whose Finish page was never applied says "off" by default, and
    // that is no choice: the box starts ticked, as on a first run
    if (const update::StateResult state = update::load_state(layout); state.ok && state.state.checks_chosen)
        s.update_checks = state.state.checks_enabled;
}

// What the command line sets on top of the recommendation (the rest of the options is the choice of the pages)
void apply_options(const Options& o, bool interactive, Settings& s) {
    s.unit = !o.no_service;
    s.model_from = o.model_from;
    if (!o.port.empty()) s.port = std::stoi(o.port);
    if (o.autostart) s.service = true;
    if (o.no_autostart) s.service = false;
    // Profiles are written only with a yes: a tick on the Finish screen (preselected) or --modify-path
    s.modify_path = !o.no_modify_path && (interactive || o.modify_path);
    if (!o.updates.empty()) s.update_checks = o.updates == "on";
}

bool valid_drafter_for(const std::string& model, const std::string& drafter) {
    return drafter == "none" || !drafter_entry_id(drafter, model).empty();
}

void apply_start_selection(const Options& o, Start& st) {
    const std::string saved_model = st.settings.model;
    const std::string saved_drafter = st.settings.drafter;
    st.settings = apply_selection(st.settings, st.selection);
    if (st.had_conf && !o.names_something() && !saved_model.empty() && st.settings.model == saved_model &&
        valid_drafter_for(saved_model, saved_drafter)) {
        st.settings.drafter = saved_drafter;
    }
}

}  // namespace

void reconcile_backend(const Options& o, Start& st) {
    if (!st.module) return;
    const std::string mod_backend = !st.module->alias().empty() ? st.module->alias() : st.module->name();
    if (o.backend.empty() && st.settings.backend == mod_backend) return;
    st.settings.backend = mod_backend;
    st.settings.vram_gb = st.recommended.vram_gb;
    // Non-catalog backends (such as cpu) cannot reuse an LLM or drafter configured for another backend
    if (resolve_model(st.recommended.model).empty()) {
        st.settings.model = st.recommended.model;
        st.settings.models = {};
        st.settings.drafter = st.recommended.drafter;
    }
}

bool make_start(const Options& o, const Target& t, bool interactive, Start& out, FlowError& err) {
    Start st;
    const std::string storage_dir = models_dir_of(t);
    st.h = detect(storage_dir);
    // once per run (0.3 s): the Mac's unified memory comes from its chip, not from a measurement
    if (st.h.os != "macos") st.h.ram_gbs = measure_ram_gbs(st.h.cores);
    st.h.disk_speed = t.release ? measure_disk(storage_dir, largest_model_file(t.models_dir)) : measure_disk(t.repo);
    // --backend names a module the hardware would not pick (cpu); an unknown name is a usage error
    st.module = o.backend.empty() ? find_module(st.h) : find_module_named(o.backend);
    if (!o.backend.empty() && !st.module) return err = {kExitUsage, "unknown backend: " + o.backend}, false;
    st.match = match_hw_class(st.h);
    st.recommended = st.module ? st.module->recommend(st.h) : Settings{};
    st.settings = with_conf(st.recommended, t, o, st.had_conf);
    reconcile_backend(o, st);
    if (!choose(o, st, interactive, st.selection, err)) return false;
    apply_start_selection(o, st);
    if (!st.had_conf || !o.priority.empty() || !o.use.empty()) {
        const bool server = (o.use.empty() ? st.settings.use : o.use) == "server";
        const Priority p = priority_from_id(o.priority.empty() ? st.settings.priority : o.priority);
        apply_room(st.settings, room_plan(st.h, server, p, st.settings.vram_gb), server, p);
    }
    resolve_context(st.module, st.settings);
    load_release_state(t, st.had_conf, st.settings);
    apply_options(o, interactive, st.settings);
    if (o.port.empty() && !st.had_conf) st.settings.port = next_free_port(st.settings.port);
    out = std::move(st);
    return true;
}

}  // namespace tona::install
