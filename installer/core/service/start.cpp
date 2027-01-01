// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/service/start.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <utility>

#include "core/catalog.h"
#include "core/config.h"
#include "core/context_plan.h"
#include "core/exit_codes.h"
#include "core/release/release_steps.h"
#include "core/room.h"
#include "core/service/autostart.h"
#include "core/service/port.h"
#include "core/setup/recommend.h"
#include "core/sys.h"
#include "update/fsutil.h"
#include "update/state.h"

namespace fs = std::filesystem;

namespace tona::install {

std::string installed_version(const Target& t) {
    if (!t.release || t.root.empty()) return "";
    std::error_code ec;
    const fs::path link = fs::path(t.root) / "current";
    if (!fs::is_symlink(link, ec)) return "";
    return fs::read_symlink(link, ec).filename().string();
}

std::string models_dir_of(const Target& t) {
    return t.release ? t.models_dir : (fs::path(t.repo) / "work/models").string();
}

namespace {

Settings with_conf(const Settings& rec, const Target& t, const Options& o, Start& st) {
    st.had_conf = st.unfinished = false;
    if (!o.conf.empty()) return st.had_conf = true, load(o.conf, rec);
    Settings s = rec;
    const std::string path = t.release ? t.conf_file : conf_path(t.repo);
    std::error_code ec;
    if (!path.empty() && fs::exists(path, ec)) st.had_conf = true, s = load(path, s);
    // The run that did not end chose after the file was written (or before it was): its choices win
    if (const std::string marker = unfinished_path(t); !marker.empty() && fs::exists(marker, ec)) {
        // ... and so does its answer about the document reader: a marker without one leaves the reader open, whatever
        // the file recorded for the models it replaces
        st.had_conf = st.unfinished = true, s.documents_known = false, s = load(marker, s);
    }
    return s;
}

bool choose(const Options& o, const Start& st, Selection& sel, FlowError& err) {
    // A platform whose model is not in the offer data (the Mac, today) keeps what its module recommends
    if (!o.names_something() && resolve_model(st.recommended.model).empty()) return sel = {}, true;
    if (o.names_something()) return selection_from_names(o.named, st.match.budget, sel, err);
    // A file that names no models is an old one: it starts from the first-run selection below
    if (st.conf_models) {
        sel = selection_from_settings(st.settings, st.match.budget);
        if (!st.settings.documents_known) tick_document_defaults(sel, st.match.budget);
        return true;
    }
    // The guided pages and --yes start from the same first-run selection, so both install the same
    sel = default_selection(st.match.budget);
    sel.knowledge_languages = default_spoken_languages(system_locale());
    sel = guided_defaults(std::move(sel), st.match.budget);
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
    s.desktop_launcher = !o.no_launcher;
    s.phone_login = !o.no_phone_app;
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
    st.settings.vram_gb = st.recommended.vram_gb, st.settings.vram_limit = false;
    // Non-catalog backends (such as cpu) cannot reuse an LLM or drafter configured for another backend
    if (resolve_model(st.recommended.model).empty()) {
        st.settings.model = st.recommended.model;
        st.settings.models = {};
        st.settings.drafter = st.recommended.drafter;
    }
}

std::string unfinished_path(const Target& t) {
    if (t.release) return t.root.empty() ? std::string{} : (fs::path(t.root) / "setup-unfinished.conf").string();
    return t.repo.empty() ? std::string{} : (fs::path(t.repo) / "work/setup-unfinished.conf").string();
}

void mark_unfinished(const Settings& s, const Target& t) {
    const std::string path = unfinished_path(t);
    if (path.empty()) return;
    std::error_code ec;
    if (t.release) try {
            update::ensure_private_root(update::Layout{t.root});
        } catch (const std::exception&) {
            return;  // no folder, no marker: the run itself reports it
        }
    else
        fs::create_directories(fs::path(path).parent_path(), ec);
    // Same text as the file the install writes, so the same reader takes it back
    write_atomic(path, t.release ? render_release_conf(s) : render(s, t.repo), 0600);
}

void clear_unfinished(const Target& t) {
    const std::string path = unfinished_path(t);
    std::error_code ec;
    if (!path.empty()) fs::remove(path, ec);
}

namespace {

int blocking(const std::vector<Note>& notes) {
    return (int)std::ranges::count_if(notes, [](const Note& n) { return n.warn; });
}

// Setup writes no VRAM limit any more: the engine takes the free memory at its start less its reserve. An older setup
// wrote one, and two kinds can stand in the file: floor((total - 1) * 10) / 10, which depends on the card alone and was
// no choice of the user (dropped, `vram_dropped` says it once), and "free memory then less 0.64 GB", which cannot be
// told from a limit the user chose (kept). A kept limit the model cannot start with gives way to what is free now.
void refresh_vram_limit(Start& st) {
    if (!st.had_conf || !st.module) return;
    // Unified memory: the server reads no VRAM limit, so a value from the file only skewed the estimates
    if (!st.module->limits().vram_limit) {
        st.settings.vram_gb = st.recommended.vram_gb, st.settings.vram_limit = false;
        return;
    }
    if (!st.settings.vram_limit) return;
    if (const Gpu* g = st.module->pick(st.h);
        g && std::abs(st.settings.vram_gb - std::floor((g->vram_total / 1e9 - 1.0) * 10) / 10) < 0.05) {
        st.settings.vram_gb = st.recommended.vram_gb, st.settings.vram_limit = false, st.settings.vram_dropped = true;
        return;
    }
    if (st.settings.vram_gb >= st.recommended.vram_gb) return;
    Settings now = st.settings;
    now.vram_gb = st.recommended.vram_gb;
    if (blocking(st.module->check(st.h, now)) < blocking(st.module->check(st.h, st.settings)))
        st.settings.vram_gb = now.vram_gb, st.settings.vram_limit = false;
}

}  // namespace

bool start_from_files(Start& st, const Target& t, const Options& o, FlowError& err) {
    st.settings = with_conf(st.recommended, t, o, st);
    // An older file may not name models at all: then the first-run defaults still apply
    st.conf_models = st.had_conf && !st.settings.models.empty();
    reconcile_backend(o, st);
    if (!choose(o, st, st.selection, err)) return false;
    apply_start_selection(o, st);
    refresh_vram_limit(st);
    return true;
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
    if (!start_from_files(st, t, o, err)) return false;
    if (!st.had_conf || !o.priority.empty() || !o.use.empty()) {
        const bool server = (o.use.empty() ? st.settings.use : o.use) == "server";
        const Priority p = priority_from_id(o.priority.empty() ? st.settings.priority : o.priority);
        apply_room(st.settings, room_plan(st.h, server, p, st.settings.vram_gb), server, p);
    }
    st.settings.ram_total_gb = static_cast<double>(st.h.ram_total) / 1e9;
    resolve_context(st.module, st.settings);
    load_release_state(t, st.had_conf, st.settings);
    apply_options(o, interactive, st.settings);
    if (o.port.empty() && !st.had_conf) st.settings.port = next_free_port(st.settings.port);
    out = std::move(st);
    return true;
}

}  // namespace tona::install
