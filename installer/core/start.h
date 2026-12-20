// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Where every run of the installer starts: the detected machine, the settings it recommends, an existing configuration
// laid over them, the choices named on the command line, and the selection that results. The pages and the commands
// without a screen both begin here, so they begin from the same state.
#pragma once

#include <string>

#include "core/cli_args.h"
#include "core/flow.h"
#include "core/module.h"
#include "core/steps.h"

namespace tona::install {

struct Start {
    Hardware h;
    const Module* module = nullptr;  // nullptr: no backend for this hardware
    HwMatch match;
    Settings recommended;  // what the module recommends, for the labels "Recommendation: ..."
    Settings settings;     // recommendation, existing configuration, room, and the selection applied
    Selection selection;
    bool had_conf = false;
    bool conf_models = false;  // the configuration names models: the earlier choice stands, no first-run defaults
    bool unfinished = false;   // the last setup began and did not end (the marker of unfinished_path)
};

// The version the release installation of this target runs: the folder `current` points to (versions/<version>); empty
// for a checkout, a first run and a layout that is not a link
std::string installed_version(const Target& t);

// Folder the models of this target go to
std::string models_dir_of(const Target& t);

// The small file that says a setup began and has not ended: it holds the choices of that run in the format of
// tona.conf, so a second run goes on with them even when the run stopped before it wrote tona.conf
std::string unfinished_path(const Target& t);
void mark_unfinished(const Settings& s, const Target& t);
void clear_unfinished(const Target& t);

// Reconciles loaded settings with the active backend module so a stale TONA_BACKEND or explicit --backend resets
// backend, VRAM budget, and (for non-catalog backends such as cpu) model/drafter before selection and room planning.
void reconcile_backend(const Options& o, Start& st);

// The part of make_start that does not look at the machine: the configuration of the target (and an unfinished run's
// choices) laid over st.settings, the selection that results, and the choices named on the command line. `st.h`,
// `st.module`, `st.match` and `st.recommended` are set.
bool start_from_files(Start& st, const Target& t, const Options& o, bool interactive, FlowError& err);

// `interactive`: a fresh machine starts with the default selection of the pages (coding and knowledge); without a
// screen it starts with the coding recommendation only, because nothing large is installed unasked. On a name that
// is wrong `err` says what and returns false.
bool make_start(const Options& o, const Target& t, bool interactive, Start& out, FlowError& err);

}  // namespace tona::install
