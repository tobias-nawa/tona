// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the centre does when a key asks for something: each action runs in a background thread when it can take long, so
// the screen keeps drawing
#include <algorithm>
#include <array>

#include "client/app.h"
#include "client/down_findings.h"
#include "client/views/text.h"
#include "core/catalog.h"
#include "core/flow.h"
#include "core/hw.h"
#include "core/module.h"
#include "core/policy/use_policy.h"
#include "core/sys.h"

namespace tona::client {

void Center::do_quit(bool stop_server, const std::string& remember) {
    const bool stop = local_ && stop_server;
    if (local_ && !remember.empty()) {
        set_value(ui_.config, "close", stop ? "stop" : "keep");
        if (const std::string err = save_config(env_, ui_.config); !err.empty())
            std::fprintf(stderr, "%s\n", err.c_str());
    }
    stop_on_exit_ = stop;
    request_quit();
}

void Center::do_switch(const std::string& id) {
    if (!local_) {
        ui_.message = tr("msg_remote_readonly");
        return;
    }
    const bool cancel = id == ui_.switching_from;  // Esc while loading: the old model comes back
    if (!cancel && id == ui_.loaded_id) {
        ui_.message = tr("msg_already_loaded");
        return;
    }
    if (busy_ && cancel) {  // the load of the new model still runs: go back once it has ended
        after_job_ = [this, id = id] { do_switch(id); };
        const ModelCard* back = ui_.offer.find(id);
        ui_.message = fill(tr("msg_switch_back_queued"), back ? back->name : id);
        return;
    }
    if (busy_) {  // another job runs: start nothing and leave the state as it is
        ui_.message = tr("msg_busy");
        return;
    }
    // The way back is a load of the old model like any other: the page says so until it is loaded, and Esc has no
    // second way back from it. The server answers "restarting" meanwhile, which says nothing about which model comes
    if (cancel) {
        ui_.switching_from.clear(), ui_.switching_to = id;
        const ModelCard* back = ui_.offer.find(id);
        ui_.message = fill(tr("msg_switch_back"), back ? back->name : id);
    } else
        ui_.switching_from = ui_.loaded_id, ui_.switching_to = id;
    background(
        tr("job_switch"),
        [this, id = id, catalog = ui_.catalog, snap = current_env()] {
            const std::string err = switch_model(snap, *control_, catalog, id);
            if (!err.empty()) post([](UiState& ui) { ui.switching_from.clear(), ui.switching_to.clear(); });
            // The switch wrote the model into tona.conf: the form must not show (or save) the old one
            else
                post([this](UiState& ui) {
                    if (!ui.settings.dirty) ui.config = load_config(env_);
                });
            return err;
        },
        true);
}

void Center::do_download(const std::string& id) {
    const std::string drafter = install::drafter_entry_id(install::default_drafter(id, ui_.config.s), id);
    background(tr("job_download"), [this, id = id, drafter = drafter] {
        return control_->download(
            id, drafter, [this](const std::string& line) { post([line = line](UiState& ui) { ui.job = line; }); });
    });
}

// The dialog of a use policy opened: fetch the live text of the publisher's page
void Center::do_fetch_policy(const std::string& id) {
    workers_.emplace_back([this, id] {
        PolicyView view;
        const install::CatalogEntry* e = install::find_entry(id);
        const install::UsePolicy p = e ? install::use_policy_of(*e) : install::UsePolicy{};
        const install::PolicyText live = p.url.empty() ? install::PolicyText{} : install::fetch_policy({}, p);
        if (live.ok)
            view = {PolicyView::State::Ready, live.text, live.sha256, !p.sha256.empty() && live.sha256 != p.sha256};
        else
            view.state = PolicyView::State::Failed;
        post([id, view](UiState& ui) {
            if (ui.modal == Modal::Policy && ui.ask_arg == id) ui.policy = view;  // the dialog may be closed by now
        });
    });
}

// The user read the live text in the dialog and accepted it: record that text, then download
void Center::do_accept_policy(const std::string& id) {
    const install::CatalogEntry* e = install::find_entry(id);
    if (!e || ui_.policy.state != PolicyView::State::Ready) return;
    const install::UsePolicy p = install::use_policy_of(*e);
    const install::PolicyText text{true, ui_.policy.text, ui_.policy.sha256};
    if (const std::string err = install::record_acceptance(*e, p, text, env_.models_dir, install::now_utc());
        !err.empty()) {
        ui_.message = err;
        return;
    }
    do_download(id);
}

void Center::do_start(bool free_port) {
    if (!local_) {
        ui_.message = tr("msg_remote_readonly");
        return;
    }
    if (!free_port) {
        background(tr("job_start"), [this] { return control_->start(); });
        return;
    }
    const int port = ui_.free_port ? ui_.free_port : port_.load() + 1;
    const std::string old_port = get_value(ui_.config, "port");
    set_value(ui_.config, "port", std::to_string(port));
    // The server reads its port from the settings file, so the file holds the new port for the start; a start that
    // fails puts the old port back, so a failed try leaves nothing changed
    if (const std::string err = save_config(env_, ui_.config); !err.empty()) {
        set_value(ui_.config, "port", old_port);
        ui_.message = err;
        return;
    }
    background(tr("job_start"), [this, old_port, port] {
        std::string err = control_->start();
        if (!err.empty()) {
            post([this, old_port](UiState& ui) {
                set_value(ui.config, "port", old_port);
                if (const std::string e = save_config(env_, ui.config); !e.empty()) ui.message = e;
            });
            return err;
        }
        // The agents read the port from the settings; this centre watches the old one, so it starts again on the new
        // port once the server is up
        port_.store(port);
        post([this](UiState&) {
            exec_.argv = {install::self_exe(), "--url", current_env().url()};
            request_quit();
        });
        return std::string();
    });
}

// The start when the centre opens and finds no server: it hides that the server ended without a stop (a crash), so the
// message line says it once
void Center::start_on_open() {
    if (crashed_after_start(env_)) ui_.message = tr("msg_started_after_crash");
    do_start(false);
}

// This centre watches one address: when the server runs on another port, it starts again there (as after "Start on
// a free port"), so the poller, the checks and the agents all follow it. UI thread only.
void Center::follow_port(const UiState& ui, int port) {
    if (!local_ || port == port_.load()) return;
    port_.store(port);
    const char* tab = ui.tab == Tab::Models ? "models" : ui.tab == Tab::Settings ? "settings" : "start";
    exec_.argv = {install::self_exe(), "--url", current_env().url(), "--tab", tab};
    request_quit();
}

// The restart applies the saved settings. A saved port change moves the server: this centre then starts again on the
// new port (as after "Start on a free port"), so the poller, the checks and the agents all follow it.
void Center::do_restart() {
    background(
        tr("job_restart"),
        [this] {
            std::string err = control_->restart();
            if (!err.empty()) return err;
            const int saved_port = load_settings(env_).port;
            post([this, saved_port](UiState& ui) {
                if (ui.settings.saved == SettingsForm::Saved::Saved && !ui.settings.dirty)
                    ui.settings.saved = SettingsForm::Saved::Applied;
                follow_port(ui, saved_port);
            });
            return std::string();
        },
        true);
}

void Center::do_update_key(const std::string& key) {
    update_requested_ = true;
    ui_.message = top::update_key(updater_.get(), key == "r" ? 'r' : key[0], confirm_);
    // A key changes what the updater reports (checks on, a check under way). The loop copies it only at the start of
    // its next round, after the frame that follows the key: copy it now.
    if (!updater_) return;
    updater_->tick();
    refresh_update();
}

void Center::do_recommendation(const std::string& arg) {
    if (arg == "apply") return apply_recommendation();
    const install::Hardware h = install::detect(env_.target().dir());
    const install::Module* m = install::find_module(h);
    if (!m) {
        ui_.message = tr("msg_no_recommendation");
        return;
    }
    // The loaded model sits in the graphics memory the scan counts as used; the proposal is for the next start
    const double own_vram = ui_.server.up && ui_.server.ready ? ui_.server.mem.tona_gpu : 0;
    const Recommendation rec = recommend_settings(h, *m, ui_.config.s, own_vram);
    const Config proposed = with_recommendation(ui_.config, rec);
    // Compared as the page shows them and the file holds them (26.8, not 26.81): equal values leave nothing to save
    if (std::ranges::all_of(recommendation_keys(),
                            [&](const std::string& k) { return get_value(ui_.config, k) == get_value(proposed, k); })) {
        ui_.message = tr("msg_recommendation_same");
        return;
    }
    // The five values are shown first (dialog_confirm); Enter fills them in
    ui_.recommendation = rec;
    ui_.modal = Modal::Confirm, ui_.ask = Ask::Recommendation, ui_.ask_arg.clear();
}

void Center::apply_recommendation() {
    const Recommendation& rec = ui_.recommendation;
    ui_.config = with_recommendation(ui_.config, rec);
    ui_.settings.dirty = true;
    ui_.message = rec.vram_kept ? fill(tr("msg_recommendation_vram"), fdec(ui_.config.s.vram_gb),
                                       fdec(rec.vram_free_gb), fdec(rec.vram_min_gb, 0))
                                : tr("msg_recommendation_set");
}

namespace {

// A saved change that the running server only reads at its start; `close` is the control center's own
bool needs_restart(const Config& before, const Config& after) {
    for (const SettingSpec& spec : setting_specs())
        if (spec.key != "close" && get_value(before, spec.key) != get_value(after, spec.key)) return true;
    return false;
}

}  // namespace

// The server restarts by itself once nothing runs (restart_due); a restart that was waiting is carried out by the
// manual restart as well
void Center::restart_when_idle() {
    SettingsForm& f = ui_.settings;
    // A server that is down picks the change up when it starts
    if (f.saved == SettingsForm::Saved::Waiting && !ui_.server.up && !restarting(ui_) && ui_.job.empty())
        f.saved = SettingsForm::Saved::Saved;
    if (!restart_due(ui_) || busy_) return;
    // Not waiting any more: a failed restart must not be tried again every frame
    ui_.settings.saved = SettingsForm::Saved::Saved;
    do_restart();
}

// `leave`: the save was asked by the question of a key that leaves the page; once it worked the key goes on
void Center::do_save(bool leave) {
    const bool restart = needs_restart(ui_.config, [&] {
        Config base;
        base.s = ui_.config.base_s, base.extras = ui_.config.base_extras;
        return base;
    }());
    const std::string err = save_config(env_, ui_.config);
    ui_.message = err.empty() ? tr("msg_saved") : err;
    if (!err.empty()) return;
    using Saved = SettingsForm::Saved;
    SettingsForm& f = ui_.settings;
    const bool waiting = f.saved == Saved::Waiting || (restart && local_ && ui_.server.up);
    f.dirty = false, f.saved = waiting ? Saved::Waiting : Saved::Saved;
    if (leave) apply(handle_key(ui_, ui_.pending_key));
}

}  // namespace tona::client
