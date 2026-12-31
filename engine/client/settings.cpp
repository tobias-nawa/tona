// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/settings.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>

#include "client/views/format.h"
#include "core/catalog.h"
#include "core/context_plan.h"
#include "core/hw.h"
#include "core/module.h"
#include "core/room.h"

namespace tona::client {

namespace {

// A function, not a variable: building the vector can throw, which a static initialiser cannot handle
const std::vector<std::string>& on_off_choices() {
    static const std::vector<std::string> choices = {"off", "on"};
    return choices;
}

std::vector<SettingSpec> make_specs() {
    using K = Kind;
    return {
        {"use", K::Choice, {"desktop", "server"}, 0, 0, 0, "", "sethelp_use", "TONA_USE"},
        {"priority", K::Choice, {"work", "balanced", "tona"}, 0, 0, 0, "", "sethelp_priority", "TONA_PRIORITY"},
        {"ram_gb", K::Number, {}, 8, 512, 2, "GB", "sethelp_ram", ""},
        {"vram_gb", K::Number, {}, 4, 128, 0.5, "GB", "sethelp_vram", ""},
        {"agents", K::Number, {}, 1, install::kMaxAgents, 1, "", "sethelp_agents", ""},
        {"context", K::Choice, {"auto", "32K", "64K", "128K", "256K"}, 0, 0, 0, "", "sethelp_context", ""},
        {"oea", K::Toggle, on_off_choices(), 0, 0, 0, "", "sethelp_oea", ""},
        {"api_key", K::Toggle, on_off_choices(), 0, 0, 0, "", "sethelp_api_key", ""},
        {"port", K::Number, {}, 1024, 65535, 1, "", "sethelp_port", ""},
        {"close", K::Choice, {"ask", "keep", "stop"}, 0, 0, 0, "", "sethelp_close", "TONA_CLOSE"},
        {"clock_hold", K::Toggle, on_off_choices(), 0, 0, 0, "", "sethelp_clock_hold", ""},
        {"effort", K::Choice, {"low", "medium", "high"}, 0, 0, 0, "", "sethelp_effort", ""},
        {"drafter", K::Choice, {"mtp", "dflash", "none"}, 0, 0, 0, "", "sethelp_drafter", ""},
        {"prompt_cache_gb", K::Number, {}, 0, 256, 4, "GB", "sethelp_cache", ""},
    };
}

// Same tolerance as the installer's ram_custom_ (installer/tui.cpp): a limit within it of the plan is automatic
constexpr double kAutoTolerance = 0.05;

std::string number_text(double v) { return std::format("{:g}", v); }

const std::string& extra_or(const Config& c, const std::string& conf_key, const std::string& fallback) {
    const auto it = c.extras.find(conf_key);
    return it != c.extras.end() && !it->second.empty() ? it->second : fallback;
}

}  // namespace

const std::vector<SettingSpec>& setting_specs() {
    static const std::vector<SettingSpec> specs = make_specs();
    return specs;
}

bool typed_number(const SettingSpec& spec) { return spec.kind == Kind::Number && spec.key == "port"; }

const SettingSpec* find_setting(const std::string& key) {
    for (const SettingSpec& s : setting_specs())
        if (s.key == key) return &s;
    return nullptr;
}

std::function<void(install::Settings&)> local_resolver(const Env& env, std::string initial_use,
                                                       std::string initial_priority) {
    // Hardware detection reads the system: once per resolver, and only when a setting changes
    auto hw = std::make_shared<std::optional<install::Hardware>>();
    auto module = std::make_shared<std::optional<const install::Module*>>();
    auto prev_use = std::make_shared<std::string>(std::move(initial_use));
    auto prev_priority = std::make_shared<std::string>(std::move(initial_priority));
    // shared, not copied into the closure: a copy of Env can throw where std::function moves the closure
    auto e = std::make_shared<const Env>(env);
    return [e, hw, module, prev_use, prev_priority](install::Settings& s) {
        if (!*hw) *hw = install::detect(e->target().dir());
        const bool use_changed = !prev_use->empty() && *prev_use != s.use;
        const bool prio_changed = !prev_priority->empty() && *prev_priority != s.priority;
        if ((use_changed || prio_changed) && (*hw)->ram_total > 0) {
            const install::RoomPlan rp =
                install::room_plan(**hw, s.use == "server", install::priority_from_id(s.priority), s.vram_gb);
            s.ram_gb = rp.tona;
        }
        *prev_use = s.use;
        *prev_priority = s.priority;
        if (!*module) *module = install::find_module(**hw);
        s.ram_total_gb = static_cast<double>((*hw)->ram_total) / 1e9;
        install::resolve_context(**module, s);
    };
}

std::function<AutoPlan(const install::Settings&, double)> local_planner(const Env& env) {
    struct State {
        std::optional<install::Hardware> hw;
        const install::Module* module = nullptr;
        std::map<std::string, AutoPlan> memo;
    };
    auto st = std::make_shared<State>();
    auto e = std::make_shared<const Env>(env);
    return [e, st](const install::Settings& cur, double own_vram_bytes) -> AutoPlan {
        const std::string key = std::format("{}/{}/{:.0f}", cur.use, cur.priority, own_vram_bytes / 1e9);
        if (const auto it = st->memo.find(key); it != st->memo.end()) return it->second;
        if (!st->hw) {
            st->hw = install::detect(e->target().dir());
            st->module = install::find_module(*st->hw);
        }
        AutoPlan plan;
        if (st->module) {
            const Recommendation r = recommend_settings(*st->hw, *st->module, cur, own_vram_bytes);
            plan = {r.settings.ram_gb, r.settings.vram_gb, true};
        }
        return st->memo[key] = plan;
    };
}

std::function<std::string(const std::string&, double)> local_limit_check(const Env& env) {
    // card_gb < 0: not read yet; 0: no card to compare with (Apple silicon shares the main memory, no card found)
    auto card_gb = std::make_shared<double>(-1);
    auto e = std::make_shared<const Env>(env);
    return [e, card_gb](const std::string& key, double value) -> std::string {
        if (key != "vram_gb") return {};
        if (*card_gb < 0) {
            const install::Hardware h = install::detect(e->target().dir());
            *card_gb = 0;
            for (const install::Gpu& g : h.gpus)
                if (!g.integrated && g.vendor != "Apple" && h.os != "macos")
                    *card_gb = std::max(*card_gb, install::nominal_vram_gb(g.vram_total));
        }
        if (*card_gb <= 0 || value <= *card_gb) return {};
        return std::format("vram_gb: {:g} is more than the {:g} GB this graphics card has", value, *card_gb);
    };
}

Recommendation recommend_settings(const install::Hardware& hw, const install::Module& module,
                                  const install::Settings& current, double own_vram_bytes) {
    install::Hardware free_hw = hw;
    if (const install::Gpu* picked = module.pick(hw))
        for (install::Gpu& g : free_hw.gpus)
            if (&g - free_hw.gpus.data() == picked - hw.gpus.data())
                g.vram_used = std::max<int64_t>(0, g.vram_used - static_cast<int64_t>(own_vram_bytes));
    Recommendation r;
    r.settings = module.recommend(free_hw);
    install::Settings& s = r.settings;
    if (hw.ram_total > 0) {
        const bool server = current.use == "server";
        const install::Priority p = install::priority_from_id(current.priority);
        install::apply_room(s, install::room_plan(hw, server, p, s.vram_gb), server, p);
        s.ram_total_gb = static_cast<double>(hw.ram_total) / 1e9;
        install::resolve_context(&module, s);
    }
    if (const SettingSpec* spec = find_setting("vram_gb"); spec && s.vram_gb > 0 && s.vram_gb < spec->min) {
        r.vram_kept = true, r.vram_free_gb = s.vram_gb, r.vram_min_gb = spec->min;
        s.vram_gb = current.vram_gb, s.vram_limit = current.vram_limit;
    }
    return r;
}

const std::vector<std::string>& recommendation_keys() {
    static const std::vector<std::string> keys = {"ram_gb", "vram_gb", "context"};
    return keys;
}

Config with_recommendation(const Config& c, const Recommendation& rec) {
    Config out = c;
    install::Settings& s = out.s;
    s.ram_gb = rec.settings.ram_gb, s.vram_gb = rec.settings.vram_gb, s.vram_limit = false;
    s.ctx = rec.settings.ctx, s.ctx_auto = rec.settings.ctx_auto;
    return out;
}

Config load_config(const Env& env) {
    Config c;
    c.s = load_settings(env);
    c.extras = install::read_values(env.conf);
    c.base_s = c.s;
    c.base_extras = c.extras;
    c.resolve = local_resolver(env, c.s.use, c.s.priority);
    c.limit_check = local_limit_check(env);
    c.planner = local_planner(env);
    return c;
}

namespace {

// A drafter the server cannot open stops the model from loading: refuse the setting while its files are missing
std::string drafter_problem(const Env& env, const install::Settings& s) {
    if (s.drafter.empty() || s.drafter == "none") return {};
    const install::CatalogEntry* e = install::find_entry(install::drafter_entry_id(s.drafter, s.model));
    if (!e) return "drafter: there is no " + s.drafter + " drafter for " + s.model;
    if (!install::model_present(s.models_dir.empty() ? env.models_dir : s.models_dir, *e))
        return "drafter: " + s.drafter + " is not installed for " + s.model + "; download it first";
    return {};
}

}  // namespace

std::string save_config(const Env& env, Config& c) {
    // The file may have changed since the load (a model switch, `tona use`, the app): start from it, apply the keys
    // this Config changed
    Config fresh = load_config(env);
    if (c.resolve) fresh.resolve = c.resolve;
    Config base;
    base.s = c.base_s, base.extras = c.base_extras;
    const bool drafter_changed = get_value(c, "drafter") != get_value(base, "drafter");
    for (const SettingSpec& spec : setting_specs()) {
        const std::string now = get_value(c, spec.key);
        if (now == get_value(base, spec.key)) continue;
        if (const std::string err = set_value(fresh, spec.key, now); !err.empty()) return err;
    }
    if (drafter_changed)
        if (const std::string err = drafter_problem(env, fresh.s); !err.empty()) return err;
    if (const std::string err = save_settings(env, fresh.s); !err.empty()) return err;
    install::Values mine;
    for (const SettingSpec& spec : setting_specs())
        if (!spec.conf_key.empty() && fresh.extras.contains(spec.conf_key))
            mine[spec.conf_key] = fresh.extras.at(spec.conf_key);
    if (!mine.empty())
        if (const std::string err = install::set_values(env.conf, mine); !err.empty()) return err;
    fresh.base_s = fresh.s, fresh.base_extras = fresh.extras;
    c = std::move(fresh);
    return {};
}

namespace {

std::string on_off(bool b) { return b ? "on" : "off"; }

}  // namespace

std::string get_value(const Config& c, const std::string& key) {
    const install::Settings& s = c.s;
    const std::map<std::string, std::function<std::string()>> getters = {
        {"ram_gb", [&] { return number_text(s.ram_gb); }},
        {"vram_gb", [&] { return s.vram_limit ? number_text(s.vram_gb) : std::string("auto"); }},
        {"agents", [&] { return s.agents_auto ? std::string("automatic") : std::to_string(s.seqs); }},
        {"context", [&] { return s.ctx_auto ? std::string("auto") : install::context_text(s.ctx); }},
        {"oea", [&] { return on_off(s.oea); }},
        {"api_key", [&] { return on_off(s.api_key); }},
        {"port", [&] { return std::to_string(s.port); }},
        {"clock_hold", [&] { return on_off(s.clock_hold); }},
        {"effort", [&] { return s.effort; }},
        {"drafter", [&] { return s.drafter; }},
        {"prompt_cache_gb", [&] { return number_text(s.prompt_cache_gb); }},
        {"model", [&] { return s.model; }},  // read-only: no setting_specs entry, `tona use` changes it
        {"use", [&] { return extra_or(c, "TONA_USE", "desktop"); }},
        {"priority", [&] { return extra_or(c, "TONA_PRIORITY", "balanced"); }},
        {"close", [&] { return extra_or(c, "TONA_CLOSE", "ask"); }},
    };
    const auto it = getters.find(key);
    return it == getters.end() ? std::string() : it->second();
}

namespace {

std::string parse_number(const SettingSpec& spec, const std::string& value, double& out) {
    char* end = nullptr;
    out = std::strtod(value.c_str(), &end);
    if (value.empty() || end != value.c_str() + value.size() || !std::isfinite(out))
        return spec.key + ": not a number: " + value;
    if (out < spec.min || out > spec.max)
        return std::format("{}: {} is outside {:g} to {:g}", spec.key, value, spec.min, spec.max);
    return {};
}

void store_number(install::Settings& s, const std::string& key, double v) {
    if (key == "ram_gb") s.ram_gb = v;
    if (key == "vram_gb") s.vram_gb = v, s.vram_limit = true;  // a number typed by hand is a limit
    if (key == "agents") s.seqs = (int)v, s.agents_auto = false;
    if (key == "port") s.port = (int)v;
    if (key == "prompt_cache_gb") s.prompt_cache_gb = v;
}

void store_text(Config& c, const SettingSpec& spec, const std::string& v) {
    const std::string& key = spec.key;
    if (!spec.conf_key.empty()) c.extras[spec.conf_key] = v;
    if (key == "context") {
        c.s.ctx_auto = v == "auto";
        if (!c.s.ctx_auto) c.s.ctx = install::parse_context(v);
    }
    if (key == "use") c.s.use = v;
    if (key == "priority") c.s.priority = v;
    if (key == "oea") c.s.oea = v == "on";
    if (key == "api_key") c.s.api_key = v == "on";
    if (key == "clock_hold") c.s.clock_hold = v == "on";
    if (key == "effort") c.s.effort = v;
    if (key == "drafter") c.s.drafter = v;
}

// The context of "auto" follows what it is made of; `use` and `priority` also recompute ram_gb via the resolver
void resolve_after(Config& c, const std::string& key) {
    if (c.resolve && (key == "agents" || key == "context" || key == "ram_gb" || key == "use" || key == "priority"))
        c.resolve(c.s);
}

// Handles the automatic string forms of numeric keys (vram_gb "auto", agents "automatic").
bool set_auto_keyword(Config& c, const std::string& key, const std::string& value) {
    if (key == "vram_gb" && value == "auto") {  // no limit: the engine takes the free memory at its start
        c.s.vram_limit = false;
        resolve_after(c, key);
        return true;
    }
    if (key == "agents" && value == "automatic") {  // engine picks up to the model's maximum
        c.s.agents_auto = true;
        resolve_after(c, key);
        return true;
    }
    return false;
}

std::string choice_refusal(const Config& c, const std::string& key, const std::string& value) {
    if (key == "api_key" && value == "off" && c.s.network)
        return "api_key: required while network access (TONA_NETWORK=1) is enabled";
    return {};
}

}  // namespace

std::string set_value(Config& c, const std::string& key, const std::string& value) {
    const SettingSpec* spec = find_setting(key);
    if (!spec) return "unknown setting: " + key;
    if (set_auto_keyword(c, key, value)) return {};
    if (spec->kind == Kind::Number) {
        double v = 0;
        if (const std::string err = parse_number(*spec, value, v); !err.empty()) return err;
        if (c.limit_check)
            if (const std::string err = c.limit_check(key, v); !err.empty()) return err;
        store_number(c.s, key, v);
        resolve_after(c, key);
        return {};
    }
    if (std::find(spec->choices.begin(), spec->choices.end(), value) == spec->choices.end()) {
        std::string all;
        for (const std::string& ch : spec->choices) all += (all.empty() ? "" : "|") + ch;
        return std::format("{}: {} is not one of {}", key, value, all);
    }
    if (const std::string err = choice_refusal(c, key, value); !err.empty()) return err;
    const install::Settings prev = c.s;
    store_text(c, *spec, value);
    resolve_after(c, key);
    if (key == "context" && value == "auto" && !c.s.ctx_auto) {
        c.s = prev;
        return "context: auto is not supported on this backend; choose 32K, 64K, 128K, or 256K";
    }
    return {};
}

Room room_of(const Config& c) {
    const std::string use = get_value(c, "use"), priority = get_value(c, "priority");
    if (use == "server" && priority == "tona") return Room::Tona;
    if (use == "desktop" && priority == "work") return Room::Work;
    if (use == "desktop" && priority == "balanced") return Room::Balanced;
    return Room::Custom;
}

Room closest_room(const Config& c) {
    if (const Room r = room_of(c); r != Room::Custom) return r;
    const std::string priority = get_value(c, "priority");
    return priority == "work" ? Room::Work : priority == "tona" ? Room::Tona : Room::Balanced;
}

std::string set_room(Config& c, Room room) {
    const char* use = room == Room::Tona ? "server" : "desktop";
    const char* priority = room == Room::Work ? "work" : room == Room::Tona ? "tona" : "balanced";
    if (const std::string err = set_value(c, "use", use); !err.empty()) return err;
    return set_value(c, "priority", priority);
}

AutoPlan auto_plan(const Config& c, double own_vram_bytes) {
    return c.planner ? c.planner(c.s, own_vram_bytes) : AutoPlan{};
}

bool is_automatic(const Config& c, const AutoPlan& plan, const std::string& key) {
    if (!plan.known) return false;
    if (key == "ram_gb") return std::abs(c.s.ram_gb - plan.ram_gb) <= kAutoTolerance;
    if (key == "vram_gb") return !c.s.vram_limit || std::abs(c.s.vram_gb - plan.vram_gb) <= kAutoTolerance;
    return false;
}

std::string set_automatic(Config& c, const AutoPlan& plan, const std::string& key) {
    if (!plan.known) return {};
    if (key == "vram_gb") return set_value(c, key, "auto");
    return set_value(c, key, number_text(plan.ram_gb));
}

std::string step_value(const Config& c, const SettingSpec& spec, int direction) {
    const std::string now = get_value(c, spec.key);
    if (spec.kind == Kind::Number) {
        const double cur = spec.key == "agents" && c.s.agents_auto ? static_cast<double>(c.s.seqs) : to_double(now);
        const double v = std::clamp(cur + direction * spec.step, spec.min, spec.max);
        return number_text(v);
    }
    const auto it = std::find(spec.choices.begin(), spec.choices.end(), now);
    const long n = (long)spec.choices.size(), at = it == spec.choices.end() ? 0 : it - spec.choices.begin();
    if (spec.kind == Kind::Toggle) return spec.choices[(at + 1) % n];
    return spec.choices[(size_t)std::clamp(at + direction, 0L, n - 1)];
}

}  // namespace tona::client
