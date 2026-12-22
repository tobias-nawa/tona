// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/doctor.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>

#include "base/io/httplib_include.h"
#include "client/control.h"
#include "client/server_log.h"
#include "client/views/text.h"
#include "core/catalog.h"
#include "core/config.h"
#include "core/context_plan.h"
#include "core/hw.h"
#include "core/module.h"
#include "core/room.h"
#include "core/sys.h"
#include "offer/offer.h"

namespace fs = std::filesystem;

namespace tona::client {

namespace {

bool present(const std::vector<install::ModelInfo>& cat, const std::string& id) {
    for (const install::ModelInfo& m : cat)
        if (m.id == id) return m.present;
    return id.empty();
}

// Files of a model that is not complete: its folder holds something, but the sizes or the marks do not check out
bool partly_there(const Env& env, const std::string& id) {
    if (id.empty()) return false;
    const install::Target t = env.target();
    const install::CatalogEntry* e = t.release ? install::find_entry(id) : nullptr;
    const fs::path dir = e ? install::model_dir(t.models_dir, *e) : fs::path(env.repo) / "work/models" / id;
    std::error_code ec;
    return fs::is_directory(dir, ec) && !fs::is_empty(dir, ec);
}

// A model file that exists but cannot be opened (permissions, a stale mount): "unreadable", not "missing"
bool unreadable(const Env& env, const std::string& id) {
    if (id.empty()) return false;
    const install::Target t = env.target();
    const install::CatalogEntry* e = t.release ? install::find_entry(id) : nullptr;
    if (!e || e->files.empty()) return false;
    const fs::path file = install::model_dir(t.models_dir, *e) / e->files[0].name();
    std::error_code ec;
    if (!fs::exists(file, ec)) return !ec;  // a path that cannot be examined is not "missing" either
    return !std::ifstream(file, std::ios::binary).good();
}

std::string unit_state() {
    if (!install::which("systemctl")) return {};
    const install::RunResult r = install::run("systemctl --user is-active tona-server 2>/dev/null");
    return install::trim(r.out);
}

}  // namespace

bool toolchain_needed(bool release, const install::Module* module) {
    return !release && module && module->name().starts_with("hip-");
}

void apply_plan_facts(const install::Hardware& h, const install::Settings& s, Facts& f) {
    f.agents = s.seqs, f.ctx = s.ctx, f.ctx_auto = s.ctx_auto;
    if (const install::Module* m = install::find_module(h)) {
        f.agents_max = m->limits().max_agents;
        install::Settings plan = s;  // what "auto" would give for these agents and this RAM limit
        plan.ctx_auto = true, plan.seqs = std::min(s.seqs, f.agents_max);
        f.ctx_fit = m->limits().auto_context ? m->auto_context(plan) : 0;
    }
    // Free graphics memory counts only while no server of ours holds some of it
    if (f.port_state != PortState::Ours)
        for (const install::Gpu& g : h.gpus)
            if (!g.integrated && g.vram_total > 0 && h.os != "macos")
                f.vram_free_gb = std::max(f.vram_free_gb, (double)(g.vram_total - g.vram_used) / 1e9);
}

void apply_hw_facts(const install::Hardware& h, Facts& f) {
    f.ram_total_gb = install::nominal_ram_gb(h);  // the size on the box, as `tona setup` shows it
    f.unified_memory = h.os == "macos";
    f.windows = h.os == "windows";
    for (const install::Gpu& g : h.gpus)
        if (!g.integrated) {
            f.vram_total_gb = std::max(f.vram_total_gb, (double)g.vram_total / 1e9);
            f.vram_shown_gb = std::max(f.vram_shown_gb, install::nominal_vram_gb(g.vram_total));
            if (g.vendor == "Apple") f.unified_memory = true;
        }
}

Facts gather_facts(const Env& env, const install::Settings& s) {
    Facts f;
    f.release = env.release;
    f.server_binary = install::native_path(install::exe_name(
        env.release ? env.root + "/current/bin/tona-server" : env.repo + "/work/build/engine/tona-server"));
    f.server_binary_exists = fs::exists(f.server_binary);
    const install::Hardware h = install::detect(env.target().dir());
    f.toolchain_needed = toolchain_needed(env.release, install::find_module(h));
    f.toolchain_path = install::native_path(env.repo + "/work/rocm-10.1/bin/hipconfig");
    f.toolchain_exists = fs::exists(f.toolchain_path);
    const std::vector<install::ModelInfo> cat = installed_catalog(env);
    f.model_id = s.model, f.drafter_id = install::drafter_entry_id(s.drafter, s.model);
    f.model_present = present(cat, f.model_id), f.drafter_present = present(cat, f.drafter_id);
    f.model_unreadable = !f.model_present && unreadable(env, f.model_id);
    f.drafter_unreadable = !f.drafter_present && unreadable(env, f.drafter_id);
    f.model_damaged = !f.model_present && !f.model_unreadable && partly_there(env, f.model_id);
    f.drafter_damaged = !f.drafter_present && !f.drafter_unreadable && partly_there(env, f.drafter_id);
    f.models_installed =
        std::any_of(cat.begin(), cat.end(), [](const install::ModelInfo& m) { return m.kind == "model" && m.present; });
    f.bad_values = install::invalid_values(install::read_values(env.conf));
    f.profile_needed = env.release ? (install::find_profile(s.model) != nullptr)
                                   : fs::exists(fs::path(env.repo) / "toolchain/profiles" / (s.model + ".bin"));
    f.profile_path = install::native_path(env.release ? env.root + "/profiles/" + s.model + ".bin"
                                                      : env.repo + "/work/profile/" + s.model + ".bin");
    f.profile_exists = fs::exists(f.profile_path);
    f.port = s.port, f.port_state = probe_port(s.port);
    if (const int running = following_running_server(env).port; running != env.port) f.running_port = running;
    f.unit_state = unit_state();
    // A server that answers has started: an old error line at the end of a quiet log is not its state
    if (f.port_state != PortState::Ours && f.running_port == 0) f.last_error = last_start_error(env);
    apply_hw_facts(h, f);
    f.ram_limit_gb = s.ram_gb, f.vram_limit_gb = static_cast<double>(s.vram_limit) * s.vram_gb;  // 0: no limit
    apply_plan_facts(h, s, f);
    f.key_path = resolve_local_api_key_file(env);
    f.key_needed = !f.key_path.empty();
    std::error_code key_ec;
    f.key_exists = f.key_needed && fs::exists(f.key_path, key_ec);
    f.background = env.background();
    return f;
}

namespace {

Check check(const char* name, bool ok, std::string detail, std::string fix = "") {
    return {name, ok, std::move(detail), ok ? "" : std::move(fix)};
}

// The name of a model as the Models page shows it; the catalog id is for commands, not for people
std::string model_label(const std::string& id) {
    if (const offer::ModelCard* c = offer::model_card(id)) return c->name;
    if (const install::CatalogEntry* e = install::find_entry(id)) return e->title;
    return id;
}

Check models_check(const Facts& f) {
    const auto state = [](bool present, bool damaged, bool unreadable) {
        return present ? " ok" : unreadable ? " unreadable" : damaged ? " incomplete" : " missing";
    };
    // No model chosen: "ok" only when something is installed to choose from, never for an empty install
    std::string models = f.model_id.empty()
                             ? (f.models_installed ? "none chosen" : "none installed")
                             : model_label(f.model_id) + state(f.model_present, f.model_damaged, f.model_unreadable);
    if (!f.drafter_id.empty())
        models += std::string(", drafter") + state(f.drafter_present, f.drafter_damaged, f.drafter_unreadable);
    const bool models_ok = f.model_id.empty() ? f.models_installed : f.model_present && f.drafter_present;
    const std::string models_fix = f.model_unreadable || f.drafter_unreadable
                                       ? "check the permissions of the models folder, or download the model again"
                                   : f.model_id.empty() && !f.models_installed ? "tona setup"
                                                                               : "tona models (then d on the model)";
    return check("models", models_ok, models, models_fix);
}

std::vector<Check> file_checks(const Facts& f) {
    std::vector<Check> out;
    out.push_back(check("binaries", f.server_binary_exists, f.server_binary, f.release ? "tona setup" : "just build"));
    if (f.toolchain_needed) out.push_back(check("toolchain", f.toolchain_exists, f.toolchain_path, "scripts/setup.sh"));
    out.push_back(models_check(f));
    if (f.profile_needed) out.push_back(check("profile", f.profile_exists, f.profile_path, "tona setup"));
    out.push_back(check("key", !f.key_needed || f.key_exists, f.key_needed ? f.key_path : "not needed",
                        f.release ? "tona setup" : "just start creates it, or tona setup"));
    return out;
}

std::string join(const std::vector<std::string>& v) {
    std::string out;
    for (const std::string& x : v) out += (out.empty() ? "" : "; ") + x;
    return out;
}

// An unset limit is "no limit", not a number compared with the machine
std::vector<Check> memory_checks(const Facts& f) {
    std::vector<Check> out;
    const bool ram_set = f.ram_limit_gb > 0;
    const bool ram_ok = !ram_set || f.ram_total_gb <= 0 || f.ram_limit_gb <= f.ram_total_gb - 4;
    out.push_back(
        check("ram", ram_ok,
              ram_set ? std::format("limit {:g} of {:.0f} GB", f.ram_limit_gb, f.ram_total_gb) : "no limit set",
              std::format("leave 4 GB for the system: tona config set ram_gb {:.0f}", f.ram_total_gb - 4)));
    const bool vram_set = f.vram_limit_gb > 0;
    const double vram_cap = f.unified_memory ? f.vram_total_gb + 0.1 : f.vram_total_gb - 1;
    const bool over_card = vram_set && f.vram_total_gb > 0 && f.vram_limit_gb > vram_cap;
    // The limit is also compared with what the card has free now: other programs may hold the memory the limit counts
    // on
    const bool over_free = vram_set && f.vram_free_gb > 0 && f.vram_limit_gb > f.vram_free_gb;
    std::string detail = vram_set ? std::format("limit {:g} of {:.0f} GB", f.vram_limit_gb,
                                                f.vram_shown_gb > 0 ? f.vram_shown_gb : f.vram_total_gb)
                                  : "no limit set";
    if (over_free && !over_card) detail += std::format(", {:.1f} GB free now", f.vram_free_gb);
    out.push_back(
        check("vram", !over_card && !over_free, detail,
              over_card ? std::format("leave 1 GB for the desktop: tona config set vram_gb {:.0f}", f.vram_total_gb - 1)
                        : std::format("other programs hold the graphics memory: close them, or tona config "
                                      "set vram_gb {:.0f}",
                                      std::floor(f.vram_free_gb))));
    return out;
}

// Agents and context against what the backend allows and the RAM limit holds, and numbers of the file that were not
// taken. Only a problem is a line: a setting that is fine needs no "ok" on every screen.
std::vector<Check> plan_checks(const Facts& f) {
    std::vector<Check> out;
    if (f.agents_max > 0 && f.agents > f.agents_max)
        out.push_back(check("agents", false, std::format("{} set, the backend allows {}", f.agents, f.agents_max),
                            std::format("tona config set agents {}", f.agents_max)));
    if (f.ctx_fit > 0 && !f.ctx_auto && f.ctx > f.ctx_fit)
        out.push_back(check("context", false,
                            std::format("{} per agent, the RAM limit holds {}", install::context_text(f.ctx),
                                        install::context_text(f.ctx_fit)),
                            std::format("tona config set context {} (or auto)", install::context_text(f.ctx_fit))));
    if (!f.bad_values.empty())
        out.push_back(check("config", false, join(f.bad_values),
                            "correct the value in the settings file, or tona config set <key> <value>"));
    return out;
}

std::vector<Check> state_checks(const Facts& f) {
    std::vector<Check> out;
    const char* port_word = f.port_state == PortState::Free   ? "free"
                            : f.port_state == PortState::Ours ? "ours"
                            : f.port_state == PortState::Silent
                                ? "accepts connections, no answer yet (a busy Tona server, or another program)"
                                : "busy";
    if (f.running_port > 0) {
        out.push_back(check("port", false, std::format("{} saved, the server still runs on {}", f.port, f.running_port),
                            "tona restart"));
    } else {
        out.push_back(check("port", f.port_state != PortState::Busy, std::format("{} {}", f.port, port_word),
                            std::format("another program holds port {}: tona config set port {}", f.port, f.port + 1)));
    }
    const char* unit_fallback = f.background ? "background process" : f.windows ? "no service manager" : "no systemd";
    out.push_back(check("unit", f.unit_state != "failed", f.unit_state.empty() ? unit_fallback : f.unit_state,
                        "systemctl --user reset-failed tona-server; journalctl --user -u tona-server -n 30"));
    out.push_back(check("last_start", f.last_error.empty(), f.last_error.empty() ? "no error in the log" : f.last_error,
                        "read the log (tona log, or key l in tona), then tona start"));
    for (Check& c : memory_checks(f)) out.push_back(std::move(c));
    for (Check& c : plan_checks(f)) out.push_back(std::move(c));
    return out;
}

}  // namespace

std::vector<Check> run_checks(const Facts& f) {
    std::vector<Check> out = file_checks(f);
    for (Check& c : state_checks(f)) out.push_back(std::move(c));
    return out;
}

}  // namespace tona::client
