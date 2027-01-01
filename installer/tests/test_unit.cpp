// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include "core/catalog.h"
#include "core/config.h"
#include "core/flow.h"
#include "core/model_memory.h"
#include "core/release/release_steps.h"
#include "core/service/autostart.h"
#include "core/service/port.h"
#include "core/service/start.h"
#include "core/sys.h"
#include "core/unit.h"
#include "port_guard.h"
#include "testing/test_support.h"
#include "update/config.h"
#include "update/fsutil.h"
#include "update/state.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

void test_unit_quote_strips_control_newlines() {
    EXPECT(in::unit_quote("/home/u\nExecStartPre=/bin/evil") == "/home/uExecStartPre=/bin/evil");
    EXPECT(in::unit_quote("/home/u\r\n[Service]\nUser=root") == "/home/u[Service]User=root");
    EXPECT(in::unit_quote("/home/u with space\nExecStartPre=/bin/evil") ==
           "\"/home/u with spaceExecStartPre=/bin/evil\"");
    const std::string with_nul("/home/u\0hidden", 14);
    EXPECT(in::unit_quote(with_nul) == "/home/uhidden");
    EXPECT(in::unit_quote("\r\n") == "\"\"");

    const std::string rendered = in::render_unit("/home/u\nExecStartPre=/bin/evil");
    EXPECT(!rendered.contains("\nExecStartPre="));
    const std::string agent = in::render_agent_unit("/home/u\r\nUser=root");
    EXPECT(!agent.contains("\nUser=root"));

    // Environment= does not expand $ variables (systemd.exec(5)); ExecStart= does.
    EXPECT(in::unit_quote("$HOME", false) == "\"$HOME\"");
    EXPECT(in::unit_quote("100%$HOME", false) == "\"100%%$HOME\"");
    EXPECT(in::unit_quote("$HOME", true) == "\"$$HOME\"");
    const std::string dollar_srv = in::render_unit("/home/u/a$b");
    EXPECT(dollar_srv.contains("Environment=\"TONA_INSTALL_DIR=/home/u/a$b\"\n"));
    EXPECT(dollar_srv.contains("ExecStart=\"/home/u/a$$b/current/bin/tona\" start --foreground\n"));
    const std::string dollar_agent = in::render_agent_unit("/home/u/a$b");
    EXPECT(dollar_agent.contains("Environment=\"TONA_INSTALL_DIR=/home/u/a$b\"\n"));
    EXPECT(dollar_agent.contains("ExecStart=\"/home/u/a$$b/current/bin/tona-agent\"\n"));
}

void test_make_start_port_autoselect() {
    TempDir dir("start-port");
    in::Target t;
    t.release = true;
    t.root = (dir.path() / "root").string();
    t.models_dir = (dir.path() / "models").string();
    t.cache_dir = (dir.path() / "cache").string();
    fs::create_directories(t.root);

    // Default port 8662 busy -> auto-selects 8663
    in::set_port_probe([](int p) { return p == 8662 ? in::PortState::Busy : in::PortState::Free; });
    in::Options o;
    o.backend = "cpu";
    in::Start st;
    in::FlowError err;
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.port == 8663);

    // Own server already listening on 8662 -> keeps 8662
    in::set_port_probe([](int p) { return p == 8662 ? in::PortState::Ours : in::PortState::Free; });
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.port == 8662);

    // Explicit --port is preserved even when busy
    in::set_port_probe([](int) { return in::PortState::Busy; });
    o.port = "8662";
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.port == 8662);

    // Existing config port is preserved even when busy
    o.port.clear();
    const fs::path conf = dir.path() / "tona.conf";
    std::ofstream(conf) << "TONA_PORT=8664\n";
    o.conf = conf.string();
    EXPECT(in::make_start(o, t, false, st, err) && st.had_conf && st.settings.port == 8664);

    tona::test::use_test_port_probe();
}

void test_models_dir_and_conf_persistence() {
    TempDir dir("models-dir-conf");
    in::Settings s;
    s.model = "coder-iq1_m";
    s.models_dir = (dir.path() / "custom-models").string();
    s.cache_dir = (dir.path() / "custom-cache").string();

    const std::string conf_text = in::render_release_conf(s);
    EXPECT(conf_text.contains("TONA_MODELS_DIR=" + s.models_dir));
    EXPECT(conf_text.contains("TONA_CACHE_DIR=" + s.cache_dir));

    const fs::path conf_file = dir.path() / "tona.conf";
    std::ofstream(conf_file) << conf_text;
    const in::Settings loaded = in::load(conf_file.string(), in::Settings{});
    EXPECT(loaded.models_dir == s.models_dir && loaded.cache_dir == s.cache_dir);

    const in::Target def_target = in::release_target((dir.path() / "root").string());
    const in::UnitSpec spec = in::unit_spec(loaded, def_target);
    EXPECT(spec.models_dir == s.models_dir && spec.prompt_cache == s.cache_dir);
    EXPECT(spec.model_file.starts_with(s.models_dir));

    const in::ServerLaunch launch = in::server_launch(spec, false);
    bool has_flag = false, has_env = false;
    for (size_t i = 0; i + 1 < launch.argv.size(); ++i)
        if (launch.argv[i] == "--models-dir" && launch.argv[i + 1] == s.models_dir) has_flag = true;
    for (const auto& [k, v] : launch.env)
        if (k == "TONA_MODELS_DIR" && v == s.models_dir) has_env = true;
    EXPECT(has_flag && has_env);
}

void test_audio_models_excluded_from_llm_primary_and_memory() {
    EXPECT(in::is_audio_model("parakeet-ultra"));
    EXPECT(in::is_audio_model("cohere-transcribe-2.0"));
    EXPECT(in::is_audio_model("nemotron-3-diarization"));
    EXPECT(!in::is_audio_model("coder-iq1_m"));

    in::Selection audio_only;
    audio_only.tasks = {"transcription"};
    audio_only.models = {"cohere-transcribe-2.0"};
    EXPECT(in::primary_model(audio_only).empty());
    const in::Settings s_audio = in::apply_selection(in::Settings{}, audio_only);
    EXPECT(s_audio.model.empty());
    EXPECT(in::models_of(s_audio) == std::vector<std::string>{"cohere-transcribe-2.0"});

    in::Selection mixed;
    mixed.tasks = {"transcription", "coding"};
    mixed.models = {"cohere-transcribe-2.0", "coder-iq1_m"};
    EXPECT(in::primary_model(mixed) == "coder-iq1_m");

    in::Settings bad;
    bad.model = "parakeet-ultra";
    EXPECT(in::render_release_conf(bad).contains("TONA_MODEL_ID=\n"));

    for (const char* id : {"parakeet-ultra", "cohere-transcribe-2.0", "nemotron-3-diarization"}) {
        const auto& mem = in::model_memory_of(id);
        EXPECT(mem.vram_min_gb(1) == 0.0 && mem.pin_all_gb() > 0.0 && mem.pin_all_gb() <= 3.0);
    }
}

void test_audio_only_launch_and_models_dir_storage() {
    TempDir dir("audio-launch-storage");
    in::Target t;
    t.release = true;
    t.root = (dir.path() / "root").string();
    t.models_dir = (dir.path() / "other-drive/nested/models").string();
    t.cache_dir = (dir.path() / "root/prompt-cache").string();
    fs::create_directories(t.root);

    // Finding 9: audio-only UnitSpec omits empty positional model arg and empty profile
    in::Settings s;
    s.model.clear();
    s.models = {"parakeet-ultra"};
    const in::UnitSpec spec = in::unit_spec(s, t);
    EXPECT(spec.model_file.empty() && spec.profile.empty() && spec.models_dir == t.models_dir);
    const in::ServerLaunch l = in::server_launch(spec, false);
    EXPECT(l.argv.size() >= 2 && l.argv[1].starts_with("--"));
    bool has_profile = false;
    for (const auto& [k, _] : l.env) has_profile = has_profile || k == "TONA_EXPERT_PROFILE";
    EXPECT(!has_profile);

    // Finding 10: make_start measures storage at models_dir_of(t), walking up to nearest existing parent
    in::Options o;
    o.backend = "cpu";
    in::Start st;
    in::FlowError err;
    EXPECT(in::make_start(o, t, false, st, err));
    EXPECT(st.h.disk_path == t.models_dir && st.h.disk_free > 0);
}

void test_release_step_platform_check_and_conf_preserve() {
    TempDir dir("platform-and-conf");
    const fs::path root = dir.path() / "root";
    const tona::update::Layout layout{root};
    tona::update::ensure_private_root(layout);
    fs::create_directories(layout.version("0.9.0"));
    tona::update::set_symlink_atomic("versions/0.9.0", layout.current().string());
    tona::update::State st_saved;
    st_saved.seq = 9;
    st_saved.platform = std::string(tona::update::kPlatformLinux);
    EXPECT(tona::update::save_state(layout, st_saved).empty());

    in::Target t = in::release_target(root.string());
    t.conf_file = (dir.path() / "cfg/tona.conf").string();
    fs::create_directories(fs::path(t.conf_file).parent_path());
    std::ofstream(t.conf_file) << "TONA_PORT=8671\nTONA_CLOSE=stop\n";

    // Finding 13: release step is done only when state.platform matches wanted platform
    in::Hardware h;
    h.os = "linux";
    in::Settings s_hip;
    s_hip.backend = "hip";
    in::Settings s_cuda;
    s_cuda.backend = "cuda";
    const in::ReleaseSources src;
    EXPECT(in::plan_release_steps(h, s_hip, t, src)[0].done);
    EXPECT(!in::plan_release_steps(h, s_cuda, t, src)[0].done);

    // Finding 17: make_start loads release t.conf_file and conf_step merges keys preserving TONA_CLOSE
    in::Options o;
    o.backend = "cpu";
    in::Start start_out;
    in::FlowError err;
    EXPECT(in::make_start(o, t, false, start_out, err));
    EXPECT(start_out.had_conf && start_out.settings.port == 8671);

    bool ran_conf = false;
    for (const in::Step& step : in::plan_release_steps(h, start_out.settings, t, src)) {
        if (step.title.starts_with("Save your settings")) {
            EXPECT(step.action([](const std::string&) {}) == 0);
            ran_conf = true;
        }
    }
    EXPECT(ran_conf);
    const in::Values merged = in::read_values(t.conf_file);
    EXPECT(merged.contains("TONA_CLOSE") && merged.at("TONA_CLOSE") == "stop");
    EXPECT(merged.contains("TONA_PORT") && merged.at("TONA_PORT") == "8671");
}

void test_conf_step_clears_optional_keys_and_preserves_client_keys() {
    TempDir dir("conf-clear-optional");
    const fs::path root = dir.path() / "root";
    fs::create_directories(root);
    in::Target t = in::release_target(root.string());
    t.conf_file = (dir.path() / "cfg/tona.conf").string();
    fs::create_directories(fs::path(t.conf_file).parent_path());
    std::ofstream(t.conf_file) << "TONA_PORT=8662\nTONA_CLOSE=stop\n"
                               << "TONA_MODELS_DIR=/mnt/old-models\nTONA_CACHE_DIR=/mnt/old-cache\n"
                               << "TONA_ROLE_EFFORT=coder:high\nTONA_KNOWLEDGE_LANGS=de,en\nTONA_BACKEND=hip\n";

    in::Settings s = in::load(t.conf_file, in::Settings{});
    EXPECT(s.models_dir == "/mnt/old-models" && s.cache_dir == "/mnt/old-cache");
    // Simulate re-running `tona setup` back to default dirs and clearing optional settings
    s.role_effort.clear();
    s.knowledge_languages.clear();
    s.backend.clear();

    in::Hardware h;
    h.os = "linux";
    bool ran_conf = false;
    for (const in::Step& step : in::plan_release_steps(h, s, t, in::ReleaseSources{})) {
        if (step.title.starts_with("Save your settings")) {
            EXPECT(step.action([](const std::string&) {}) == 0);
            ran_conf = true;
        }
    }
    EXPECT(ran_conf);
    const in::Values vals = in::read_values(t.conf_file);
    EXPECT(!vals.contains("TONA_MODELS_DIR"));
    EXPECT(!vals.contains("TONA_CACHE_DIR"));
    EXPECT(!vals.contains("TONA_ROLE_EFFORT"));
    EXPECT(!vals.contains("TONA_KNOWLEDGE_LANGS"));
    EXPECT(!vals.contains("TONA_BACKEND"));
    EXPECT(vals.contains("TONA_CLOSE") && vals.at("TONA_CLOSE") == "stop");
}

void test_make_start_reconciles_backend_override_and_stale_conf() {
    TempDir dir("start-reconcile");
    in::Target t;
    t.release = true;
    t.root = (dir.path() / "root").string();
    t.models_dir = (dir.path() / "models").string();
    t.cache_dir = (dir.path() / "cache").string();
    t.conf_file = (dir.path() / "tona.conf").string();
    fs::create_directories(t.root);
    std::ofstream(t.conf_file) << "TONA_BACKEND=hip\nTONA_MODEL_ID=coder-iq1_m\nTONA_DRAFTER=mtp\nTONA_VRAM_GB=16\n";

    // Explicit --backend cpu resets model/drafter/vram instead of inheriting hip settings
    in::Options o_cpu;
    o_cpu.backend = "cpu";
    in::Start st_cpu;
    in::FlowError err;
    EXPECT(in::make_start(o_cpu, t, false, st_cpu, err));
    EXPECT(st_cpu.had_conf && st_cpu.settings.backend == "cpu");
    EXPECT(st_cpu.settings.model == "mini-ornith" && st_cpu.settings.models.empty());
    EXPECT(st_cpu.settings.drafter == "none" && st_cpu.settings.vram_gb == 0.0);

    // Explicit --backend cuda with stale hip conf reconciles backend and VRAM before selection/release_platform
    in::Options o_cuda;
    o_cuda.backend = "cuda";
    in::Start st_cuda;
    EXPECT(in::make_start(o_cuda, t, false, st_cuda, err));
    EXPECT(st_cuda.settings.backend == "cuda" && st_cuda.settings.vram_gb == st_cuda.recommended.vram_gb);
    in::Hardware linux_h;
    linux_h.os = "linux";
    EXPECT(in::release_platform(linux_h, st_cuda.settings) == std::string(tona::update::kPlatformLinuxCuda));

    // Implicit stale TONA_BACKEND disagreeing with active module is reconciled to module alias and recommended VRAM
    in::Start st_stale;
    st_stale.module = &in::hip_gfx1200_module();
    st_stale.recommended.backend = "hip";
    st_stale.recommended.vram_gb = 16.0;
    st_stale.recommended.model = "coder-iq1_m";
    st_stale.settings.backend = "cuda";
    st_stale.settings.vram_gb = 24.0;
    st_stale.settings.model = "coder-iq1_m";
    in::reconcile_backend(in::Options{}, st_stale);
    EXPECT(st_stale.settings.backend == "hip" && st_stale.settings.vram_gb == 16.0);
    EXPECT(in::release_platform(linux_h, st_stale.settings) == std::string(tona::update::kPlatformLinux));
}

void test_checkout_save_clears_model_id_and_persists_backend() {
    TempDir dir("checkout-save");
    const std::string repo = dir.path().string();

    in::Settings first;
    first.model = "coder-iq1_m";
    first.backend = "hip";
    EXPECT(in::save(first, repo));
    const in::Values v1 = in::read_values(in::conf_path(repo));
    EXPECT(v1.contains("TONA_MODEL_ID") && v1.at("TONA_MODEL_ID") == "coder-iq1_m");
    EXPECT(v1.contains("TONA_BACKEND") && v1.at("TONA_BACKEND") == "hip");
    EXPECT(v1.contains("TONA_PROFILE") && v1.at("TONA_PROFILE").ends_with("/work/profile/coder-iq1_m.bin"));

    in::Settings second;
    second.model.clear();
    second.models = {"parakeet-ultra"};
    second.backend = "cuda";
    EXPECT(in::save(second, repo));
    const in::Values v2 = in::read_values(in::conf_path(repo));
    EXPECT(v2.contains("TONA_MODEL_ID") && v2.at("TONA_MODEL_ID").empty());
    EXPECT(v2.contains("TONA_BACKEND") && v2.at("TONA_BACKEND") == "cuda");
    EXPECT(v2.contains("TONA_PROFILE") && v2.at("TONA_PROFILE").empty());

    in::Settings defaults;
    defaults.model = "coder-iq1_m";
    const in::Settings loaded = in::load(in::conf_path(repo), defaults);
    EXPECT(loaded.model.empty() && loaded.backend == "cuda");
    EXPECT(loaded.models == std::vector<std::string>{"parakeet-ultra"});
}

struct ScopedEnv {
    const char* name;
    std::optional<std::string> prev;
    explicit ScopedEnv(const char* n, const std::string& val) : name(n) {
        if (const char* cur = std::getenv(n)) prev = cur;
        set_env(n, val.c_str());
    }
    ~ScopedEnv() {
        if (prev)
            set_env(name, prev->c_str());
        else
            unset_env(name);
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

void test_make_start_preserves_autostart_and_update_checks() {
    TempDir dir("start-preserve");
    const fs::path root = dir.path() / "root";
    const tona::update::Layout layout{root};
    tona::update::ensure_private_root(layout);

    in::Target t;
    t.release = true;
    t.root = root.string();
    t.models_dir = (dir.path() / "models").string();
    t.cache_dir = (dir.path() / "cache").string();
    t.conf_file = (dir.path() / "tona.conf").string();

    in::Options o;
    o.backend = "cpu";
    in::Start st;
    in::FlowError err;

    // Fresh install (no state.json): update_checks defaults to on
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.update_checks);

    // A state.json that says "off" only by default (the Finish page was never applied) is no answer: still on
    tona::update::State saved;
    saved.seq = 4;
    saved.checks_enabled = false;
    EXPECT(tona::update::save_state(layout, saved).empty());
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.update_checks);
    // An answer "off" is preserved unless --updates overrides it
    saved.checks_chosen = true;
    EXPECT(tona::update::save_state(layout, saved).empty());
    EXPECT(in::make_start(o, t, false, st, err) && !st.settings.update_checks);
    o.updates = "on";
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.update_checks);
    saved.checks_enabled = true;
    EXPECT(tona::update::save_state(layout, saved).empty());
    o.updates = "off";
    EXPECT(in::make_start(o, t, false, st, err) && !st.settings.update_checks);
    o.updates.clear();

    // --no-autostart parses cleanly
    in::Options parsed;
    std::string parse_err;
    const char* argv[] = {"tona setup", "--no-autostart"};
    EXPECT(in::parse_args(2, argv, parsed, parse_err) && parsed.no_autostart && !parsed.autostart);

#ifndef _WIN32
    const ScopedEnv home_guard("HOME", (dir.path() / "home").string());
    t.macos = true;
    const fs::path plist = in::launch_agent_path();
    fs::create_directories(plist.parent_path());
    std::ofstream(plist) << "<plist/>\n";

    // Fresh install without conf keeps service off; existing conf preserves autostart_on
    EXPECT(in::make_start(o, t, false, st, err) && !st.had_conf && !st.settings.service);
    std::ofstream(t.conf_file) << "TONA_PORT=8662\n";
    EXPECT(in::make_start(o, t, false, st, err) && st.had_conf && st.settings.service);
    o.no_autostart = true;
    EXPECT(in::make_start(o, t, false, st, err) && !st.settings.service);
    o.no_autostart = false;
    fs::remove(plist);
    EXPECT(in::make_start(o, t, false, st, err) && !st.settings.service);
    o.autostart = true;
    EXPECT(in::make_start(o, t, false, st, err) && st.settings.service);
#endif
}

#if defined(__linux__)
void test_install_systemd_unit_disables_when_enabled() {
    if (!fs::is_directory("/run/systemd/system")) return;
    TempDir dir("unit-disable");
    const fs::path bin = dir.path() / "bin";
    const fs::path log = dir.path() / "calls.log";
    const fs::path marker = dir.path() / "enabled";
    fs::create_directories(bin);
    const fs::path sc = bin / "systemctl";
    std::ofstream(sc) << "#!/bin/sh\necho \"$*\" >> " << log << "\n"
                      << "if [ \"$2\" = \"-q\" ] && [ \"$3\" = \"is-enabled\" ]; then\n"
                      << "  [ -f " << marker << " ] && exit 0 || exit 1\nfi\nexit 0\n";
    fs::permissions(sc, fs::perms::owner_all);
    const char* cur_path = std::getenv("PATH");
    const ScopedEnv path_guard("PATH", bin.string() + (cur_path ? std::string(":") + cur_path : ""));
    const ScopedEnv dbus_guard("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent");
    const std::string root = (dir.path() / "root").string();
    const std::string units = (dir.path() / "units").string();

    // Not enabled yet: daemon-reload only, no disable call
    EXPECT(in::install_systemd_unit(root, units, false, {}) == 0);
    std::string calls = in::read_file(log.string());
    EXPECT(calls.contains("daemon-reload") && !calls.contains("disable"));

    // Currently enabled + enable == false: reloads and disables the unit
    std::ofstream(marker) << "1\n";
    fs::remove(log);
    EXPECT(in::install_systemd_unit(root, units, false, {}) == 0);
    calls = in::read_file(log.string());
    EXPECT(calls.contains("daemon-reload") && calls.contains("disable tona-server"));

    // enable == true: reloads and enables --now
    fs::remove(log);
    EXPECT(in::install_systemd_unit(root, units, true, {}) == 0);
    calls = in::read_file(log.string());
    EXPECT(calls.contains("daemon-reload") && calls.contains("enable --now tona-server"));
}
#endif

}  // namespace

int main() {
    return tona::test::guard("unit", [&] {
        return run("unit", [&] {
            test_unit_quote_strips_control_newlines();
            test_make_start_port_autoselect();
            test_models_dir_and_conf_persistence();
            test_audio_models_excluded_from_llm_primary_and_memory();
            test_audio_only_launch_and_models_dir_storage();
            test_release_step_platform_check_and_conf_preserve();
            test_conf_step_clears_optional_keys_and_preserves_client_keys();
            test_make_start_reconciles_backend_override_and_stale_conf();
            test_checkout_save_clears_model_id_and_persists_backend();
            test_make_start_preserves_autostart_and_update_checks();
#if defined(__linux__)
            test_install_systemd_unit_disables_when_enabled();
#endif
        });
    });
}
