// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The settings the client shows and `tona config get|set` changes: one table, one set of get/set functions, so the
// Settings page and the command can never disagree. Values live in Settings (what the installer decides, written
// through the installer's config code) or, for keys the installer does not own, as extra lines of the same file.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "client/env.h"
#include "core/config.h"
#include "core/hw.h"
#include "core/module.h"
#include "core/plan.h"

namespace tona::client {

enum class Kind { Choice, Number, Toggle };

struct SettingSpec {
    std::string key;    // as in `tona config set <key>`
    std::string group;  // text key of the group on the Settings page
    Kind kind = Kind::Choice;
    std::vector<std::string> choices;   // Choice: the allowed values
    double min = 0, max = 0, step = 0;  // Number
    std::string unit;                   // "GB"
    std::string help;                   // text key
    std::string conf_key;               // key in tona.conf for the extra (non-Settings) ones, else empty
};

// A number the user types: a port has no useful step, the arrows would need a thousand presses
bool typed_number(const SettingSpec& spec);

const std::vector<SettingSpec>& setting_specs();
const SettingSpec* find_setting(const std::string& key);

// Settings and the client's own extra keys, as read from tona.conf
struct Config {
    install::Settings s;
    install::Values extras;  // TONA_USE, TONA_PRIORITY, TONA_CLOSE
    // Sets the context of "auto" after agents, context or the RAM limit changed (the backend module's plan); empty:
    // the context stays as it is
    std::function<void(install::Settings&)> resolve;
    // Refuses a value this machine cannot have (graphics memory above the card); returns the reason, empty when fine.
    // Empty function: no check (tests, remote)
    std::function<std::string(const std::string& key, double value)> limit_check;
    // What the file held when this was loaded or last saved: save_config writes only what differs from it, on top of
    // the file as it is by then, so a model switched meanwhile (by `tona use`, the app) is not undone
    install::Settings base_s;
    install::Values base_extras;
};

// A resolver for this machine: detects the hardware once, on the first call, and uses its backend module
std::function<void(install::Settings&)> local_resolver(const Env& env, std::string initial_use = {},
                                                       std::string initial_priority = {});

// The check of this machine's limits: detects the hardware once, on the first call
std::function<std::string(const std::string&, double)> local_limit_check(const Env& env);

// What the Settings page proposes with key z. `settings` holds the values to fill in; graphics memory is left as it was
// (vram_kept) when the card has less free than the field accepts.
struct Recommendation {
    install::Settings settings;
    bool vram_kept = false;
    double vram_free_gb = 0;  // what the card has free for the next start, when vram_kept
    double vram_min_gb = 0;
};

// The module's proposal as setup makes it for the same machine state, with two corrections for a running server:
// - own_vram_bytes (graphics memory Tona's loaded model holds) does not count as used, because a restart frees it;
// - main memory follows the chosen use and priority (room_plan), then the context is planned for that memory.
// A graphics memory below the field's minimum is never proposed: the current value stays.
Recommendation recommend_settings(const install::Hardware& hw, const install::Module& module,
                                  const install::Settings& current, double own_vram_bytes);

// The config with the five values of the recommendation filled in (nothing is saved)
Config with_recommendation(const Config& c, const Recommendation& rec);
// The keys the recommendation sets, in the order the page lists them
const std::vector<std::string>& recommendation_keys();

Config load_config(const Env& env);
// Writes the settings changed since the load (installer code for Settings, the extras as lines) into the file as it is
// now; a drafter that is not installed is refused. On success `c` holds what the file holds.
std::string save_config(const Env& env, Config& c);

// Value as text ("balanced", "40", "on", context "auto" or "128K"); empty for an unknown key. "model" (the id) is
// readable here but has no spec: only `tona use` changes it.
std::string get_value(const Config& c, const std::string& key);
// Checks the value against the spec and sets it; returns an error text, empty on success
std::string set_value(Config& c, const std::string& key, const std::string& value);
// One step of a Number or Choice up (+1) or down (-1), cut at the limits; Toggle flips
std::string step_value(const Config& c, const SettingSpec& spec, int direction);

}  // namespace tona::client
