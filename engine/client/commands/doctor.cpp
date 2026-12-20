// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/doctor.h"

#include <filesystem>
#include <format>

#include "base/io/httplib_include.h"
#include "client/control.h"
#include "client/server_log.h"
#include "client/views/text.h"
#include "core/catalog.h"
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

std::string unit_state() {
    if (!install::which("systemctl")) return {};
    const install::RunResult r = install::run("systemctl --user is-active tona-server 2>/dev/null");
    return install::trim(r.out);
}

}  // namespace

bool toolchain_needed(bool release, const install::Module* module) {
    return !release && module && module->name().starts_with("hip-");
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
    f.model_damaged = !f.model_present && partly_there(env, f.model_id);
    f.drafter_damaged = !f.drafter_present && partly_there(env, f.drafter_id);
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
    f.ram_limit_gb = s.ram_gb, f.vram_limit_gb = s.vram_gb;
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

std::vector<Check> file_checks(const Facts& f) {
    std::vector<Check> out;
    out.push_back(check("binaries", f.server_binary_exists, f.server_binary, f.release ? "tona setup" : "just build"));
    if (f.toolchain_needed) out.push_back(check("toolchain", f.toolchain_exists, f.toolchain_path, "scripts/setup.sh"));
    const auto state = [](bool present, bool damaged) {
        return present ? " ok" : damaged ? " incomplete" : " missing";
    };
    std::string models = f.model_id.empty() ? (f.model_present ? "ok" : "missing")
                                            : model_label(f.model_id) + state(f.model_present, f.model_damaged);
    if (!f.drafter_id.empty()) models += std::string(", drafter") + state(f.drafter_present, f.drafter_damaged);
    out.push_back(check("models", f.model_present && f.drafter_present, models, "tona models (then d on the model)"));
    if (f.profile_needed) out.push_back(check("profile", f.profile_exists, f.profile_path, "tona setup"));
    out.push_back(check("key", !f.key_needed || f.key_exists, f.key_needed ? f.key_path : "no key set",
                        f.release ? "tona setup" : "just start creates it, or tona setup"));
    return out;
}

std::vector<Check> state_checks(const Facts& f) {
    std::vector<Check> out;
    const char* port_word = f.port_state == PortState::Free   ? "free"
                            : f.port_state == PortState::Ours ? "ours"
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
    const bool ram_ok = f.ram_limit_gb <= 0 || f.ram_total_gb <= 0 || f.ram_limit_gb <= f.ram_total_gb - 4;
    out.push_back(check("ram", ram_ok, std::format("limit {:g} of {:.0f} GB", f.ram_limit_gb, f.ram_total_gb),
                        std::format("leave 4 GB for the system: tona config set ram_gb {:.0f}", f.ram_total_gb - 4)));
    const double vram_cap = f.unified_memory ? f.vram_total_gb + 0.1 : f.vram_total_gb - 1;
    const bool vram_ok = f.vram_limit_gb <= 0 || f.vram_total_gb <= 0 || f.vram_limit_gb <= vram_cap;
    out.push_back(
        check("vram", vram_ok,
              std::format("limit {:g} of {:.0f} GB", f.vram_limit_gb,
                          f.vram_shown_gb > 0 ? f.vram_shown_gb : f.vram_total_gb),
              std::format("leave 1 GB for the desktop: tona config set vram_gb {:.0f}", f.vram_total_gb - 1)));
    return out;
}

}  // namespace

std::vector<Check> run_checks(const Facts& f) {
    std::vector<Check> out = file_checks(f);
    for (Check& c : state_checks(f)) out.push_back(std::move(c));
    return out;
}

}  // namespace tona::client
