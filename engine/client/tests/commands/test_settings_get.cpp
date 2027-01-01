// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for single-shot `config set use|priority` RAM recomputation and `models get` missing-drafter recovery.
#ifndef _WIN32
#include <sys/stat.h>
#endif

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "client/commands/commands.h"
#include "client/env.h"
#include "client/settings.h"
#include "client/tests/client_testkit.h"
#include "core/context_plan.h"
#include "core/hw.h"
#include "core/module.h"
#include "core/room.h"
#include "core/sys.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

struct FakeControl : Control {
    std::vector<std::string> calls;
    std::string start() override { return calls.emplace_back("start"), ""; }
    std::string stop() override { return calls.emplace_back("stop"), ""; }
    std::string restart() override { return calls.emplace_back("restart"), ""; }
    std::string download(const std::string& id, const std::string& drafter, const LineFn& line) override {
        calls.push_back("download " + id + " " + drafter);
        line("fetching " + id);
        return "";
    }
    std::string remove(const std::string& id) override { return calls.push_back("remove " + id), ""; }
};

void test_single_shot_use_and_priority_recompute_ram_gb() {
    TempDir dir("settings-use-prio");
    fs::create_directories(dir.path() / "work");
    const Env env = Env::for_checkout(dir.path().string());
    std::ofstream(env.conf) << "TONA_RAM_GB=10\nTONA_USE=desktop\nTONA_PRIORITY=balanced\n";

    const tona::install::Hardware hw = tona::install::detect(env.target().dir());
    EXPECT(hw.ram_total > 0);
    const double expect_server = tona::install::room_plan(hw, true, tona::install::Priority::Balanced, 0.0).tona;
    const double expect_work = tona::install::room_plan(hw, false, tona::install::Priority::Work, 0.0).tona;
    const double expect_tona = tona::install::room_plan(hw, false, tona::install::Priority::Tona, 0.0).tona;

    // Single-shot `use` change on a freshly loaded Config recomputes ram_gb immediately
    Config c_use = load_config(env);
    EXPECT(c_use.s.use == "desktop" && c_use.s.ram_gb == 10.0);
    EXPECT(set_value(c_use, "use", "server").empty());
    EXPECT(c_use.s.use == "server" && c_use.s.ram_gb == expect_server);

    // Single-shot `priority` change to `work` recomputes ram_gb immediately
    Config c_work = load_config(env);
    EXPECT(set_value(c_work, "priority", "work").empty());
    EXPECT(c_work.s.priority == "work" && c_work.s.ram_gb == expect_work);

    // Single-shot `priority` change to `tona` recomputes ram_gb immediately
    Config c_tona = load_config(env);
    EXPECT(set_value(c_tona, "priority", "tona").empty());
    EXPECT(c_tona.s.priority == "tona" && c_tona.s.ram_gb == expect_tona);
    // Equal on small machines where both priorities clamp to the same budget
    EXPECT(c_tona.s.ram_gb >= c_work.s.ram_gb);

    // Setting an unrelated key or the same `use` preserves the configured ram_gb
    Config c_same = load_config(env);
    EXPECT(set_value(c_same, "use", "desktop").empty());
    EXPECT(c_same.s.ram_gb == 10.0);
    EXPECT(set_value(c_same, "agents", "1").empty());
    EXPECT(c_same.s.ram_gb == 10.0);
}

void test_models_get_downloads_when_drafter_missing() {
    TempDir dir("models-get-drafter");
    fs::create_directories(dir.path() / "work");
    const Env env = Env::for_checkout(dir.path().string());
    FakeControl ctl;
    Services svc;
    svc.control = &ctl;
    svc.offer = [] { return test_offer(); };
    bool drafter_present = false;
    bool include_drafter = true;
    bool mmproj_present = true;
    svc.catalog = [&] {
        std::vector<tona::install::ModelInfo> cat = {
            info("coder-iq1_m", "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf", true),
            info("coder-iq1_m-mmproj", "mmproj-Qwen3.8-Flash-Next-BF16.gguf", mmproj_present, "mmproj"),
        };
        if (include_drafter) cat.push_back(info("mtp-q8_0", "mtp.gguf", drafter_present, "drafter"));
        return cat;
    };

    // Base model present, required drafter missing: must download instead of reporting already installed
    {
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_command({"models", "get", "coder-iq1_m", "--yes"}, env, svc, io) == kExitOk);
        EXPECT(ctl.calls == std::vector<std::string>{"download coder-iq1_m mtp-q8_0"});
        EXPECT(!has(out.str(), "installed already") && has(out.str(), "is downloaded"));
    }

    // Drafter entry absent from catalog altogether: still downloads
    {
        include_drafter = false;
        ctl.calls.clear();
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_command({"models", "get", "coder-iq1_m", "--yes", "--json"}, env, svc, io) == kExitOk);
        EXPECT(ctl.calls == std::vector<std::string>{"download coder-iq1_m mtp-q8_0"});
        EXPECT(!has(out.str(), "already_installed"));
    }

    // Model and drafter present, companion mmproj missing: still downloads to fetch the vision tower
    {
        include_drafter = true;
        drafter_present = true;
        mmproj_present = false;
        ctl.calls.clear();
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_command({"models", "get", "coder-iq1_m", "--yes"}, env, svc, io) == kExitOk);
        EXPECT(ctl.calls == std::vector<std::string>{"download coder-iq1_m mtp-q8_0"});
        EXPECT(!has(out.str(), "installed already") && has(out.str(), "is downloaded"));
    }

    // Model, drafter, and companion mmproj all present: short-circuits with already installed
    {
        include_drafter = true;
        drafter_present = true;
        mmproj_present = true;
        ctl.calls.clear();
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_command({"models", "get", "coder-iq1_m", "--yes"}, env, svc, io) == kExitOk);
        EXPECT(ctl.calls.empty() && has(out.str(), "installed already"));
    }
}

void test_settings_rejects_nan_and_inf() {
    Config c;
    c.s.port = 8662;
    c.s.ram_gb = 32;
    c.s.vram_gb = 16;
    c.s.seqs = 2;
    c.s.prompt_cache_gb = 16;
    for (const char* bad : {"nan", "NaN", "-nan", "inf", "-inf", "infinity", "123abc", ""}) {
        EXPECT(set_value(c, "port", bad).contains("not a number") && c.s.port == 8662);
        EXPECT(set_value(c, "ram_gb", bad).contains("not a number") && c.s.ram_gb == 32);
        EXPECT(set_value(c, "vram_gb", bad).contains("not a number") && c.s.vram_gb == 16);
        EXPECT(set_value(c, "agents", bad).contains("not a number") && c.s.seqs == 2);
        EXPECT(set_value(c, "prompt_cache_gb", bad).contains("not a number") && c.s.prompt_cache_gb == 16);
    }
}

struct HomeGuard {
    std::optional<std::string> old_home;
#ifdef _WIN32
    std::optional<std::string> old_local;
#endif
    explicit HomeGuard(const fs::path& fake_home) {
        if (const char* v = std::getenv("HOME")) old_home = v;
#ifdef _WIN32
        if (const char* v = std::getenv("LOCALAPPDATA")) old_local = v;
#endif
        set_home(fake_home);
    }
    ~HomeGuard() {
        if (old_home)
            set_env("HOME", old_home->c_str());
        else
            unset_env("HOME");
#ifdef _WIN32
        if (old_local)
            set_env("LOCALAPPDATA", old_local->c_str());
        else
            unset_env("LOCALAPPDATA");
#endif
    }
    HomeGuard(const HomeGuard&) = delete;
    HomeGuard& operator=(const HomeGuard&) = delete;
};

void test_save_settings_creates_missing_api_key() {
    TempDir dir("settings-api-key");
    const fs::path fake_home = dir.path() / "home";
    fs::create_directories(fake_home);
    const HomeGuard guard(fake_home);
    unset_env("TONA_API_KEY_FILE");

    Env rel = Env::for_release((dir.path() / "root").string());
    rel.conf = (dir.path() / "tona.conf").string();
    const fs::path key_path = config_dir_of(fake_home) / "api-key";
    EXPECT(!fs::exists(key_path));

    // api_key = false does not create the key file
    tona::install::Settings off;
    off.api_key = false;
    off.network = false;
    EXPECT(save_settings(rel, off).empty());
    EXPECT(!fs::exists(key_path));

    // Enabling via `tona config set api_key on` creates the key file with >= 16 chars and 0600 permissions
    Services svc;
    std::ostringstream out, err;
    Io io{&out, &err, nullptr};
    EXPECT(run_command({"config", "set", "api_key", "on"}, rel, svc, io) == kExitOk);
    EXPECT(fs::exists(key_path));
    const std::string key = load_local_api_key(rel);
    EXPECT(key.size() == 64 && key.size() >= 16);
#ifndef _WIN32
    struct stat st{};
    EXPECT(::stat(key_path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
#endif

    // Existing key is preserved on subsequent save_settings calls
    tona::install::Settings on = load_settings(rel);
    EXPECT(on.api_key);
    EXPECT(save_settings(rel, on).empty());
    EXPECT(load_local_api_key(rel) == key);

    // Refuses `tona config set api_key off` while network access (TONA_NETWORK=1) is enabled
    tona::install::Settings lan = on;
    lan.network = true;
    EXPECT(save_settings(rel, lan).empty());
    out.str(""), err.str("");
    EXPECT(run_command({"config", "set", "api_key", "off"}, rel, svc, io) != kExitOk);
    EXPECT(err.str().contains("network") && !out.str().contains("api_key=off"));
    EXPECT(load_settings(rel).api_key);
    EXPECT(save_settings(rel, on).empty());

    // Key creation error is propagated without writing TONA_API_KEY_FILE to tona.conf
    EXPECT(save_settings(rel, off).empty());
    fs::remove(key_path);
#ifndef _WIN32
    // The temporary file has a name of its own now, so no pre-made blocker can stop it: a folder that cannot be written
    // does (not for root, which ignores the mode)
    if (::geteuid() != 0) {
        const fs::path dir = key_path.parent_path();
        fs::permissions(dir, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace);
        EXPECT(!save_settings(rel, on).empty());
        EXPECT(!load_settings(rel).api_key);
        fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace);
    }
#endif
}

void test_mac_context_32k_and_auto_rejection() {
    tona::install::Hardware mac;
    mac.os = "macos";
    mac.cpu = "Apple M1 Max";
    mac.ram_total = 32ULL * 1024 * 1024 * 1024;
    tona::install::Gpu gpu;
    gpu.vendor = "Apple";
    gpu.name = "Apple M1 Max";
    gpu.vram_total = 26800000000LL;
    mac.gpus.push_back(gpu);

    const tona::install::Module& metal = tona::install::metal_apple_module();
    Config c;
    c.s = metal.recommend(mac);
    c.resolve = [&metal](tona::install::Settings& s) { tona::install::resolve_context(&metal, s); };
    // The default is the planner's context: the KV grows on demand, so a short chat does not pay for it
    EXPECT(c.s.ctx >= 32768 && c.s.ctx_auto);
    EXPECT(get_value(c, "context") == "auto");
    EXPECT(set_value(c, "context", "32K").empty() && c.s.ctx == 32768 && !c.s.ctx_auto);
    EXPECT(get_value(c, "context") == "32K");

    // Step up to 64K and restore 32K cleanly via both step_value and set_value
    const SettingSpec& ctx_spec = *find_setting("context");
    EXPECT(step_value(c, ctx_spec, 1) == "64K");
    EXPECT(set_value(c, "context", "64K").empty() && c.s.ctx == 65536 && !c.s.ctx_auto);
    EXPECT(step_value(c, ctx_spec, -1) == "32K");
    EXPECT(set_value(c, "context", "32K").empty() && c.s.ctx == 32768 && !c.s.ctx_auto);
    EXPECT(get_value(c, "context") == "32K");

    // "auto" works on the Mac: the plan of the Metal module, never below the 32K floor, and it is stored
    EXPECT(set_value(c, "context", "auto").empty() && c.s.ctx_auto && c.s.ctx >= 32768);
    EXPECT(get_value(c, "context") == "auto");
    EXPECT(set_value(c, "context", "32K").empty() && c.s.ctx == 32768 && !c.s.ctx_auto);

    TempDir dir("settings-mac-ctx");
    fs::create_directories(dir.path() / "work");
    const Env env = Env::for_checkout(dir.path().string());
    EXPECT(save_settings(env, c.s).empty());
    Services svc;
    svc.resolve = c.resolve;
    svc.status = [] { return parse_status({}, false, "refused"); };
    std::ostringstream out, err_out;
    Io io{&out, &err_out, nullptr};
    EXPECT(run_command({"config", "set", "context", "auto"}, env, svc, io) == kExitOk);
    EXPECT(load_settings(env).ctx_auto);
    EXPECT(run_command({"config", "set", "context", "64K"}, env, svc, io) == kExitOk);
    EXPECT(run_command({"config", "set", "context", "32K"}, env, svc, io) == kExitOk);
    EXPECT(load_settings(env).ctx == 32768 && !load_settings(env).ctx_auto);
}

void test_agents_automatic_and_number() {
    Config c;
    c.s.backend = "hip", c.s.agents_auto = true, c.s.seqs = 2;
    EXPECT(get_value(c, "agents") == "automatic");
    EXPECT(set_value(c, "agents", "3").empty());
    EXPECT(!c.s.agents_auto && c.s.seqs == 3 && get_value(c, "agents") == "3");
    EXPECT(set_value(c, "agents", "automatic").empty());
    EXPECT(c.s.agents_auto && get_value(c, "agents") == "automatic");
    EXPECT(set_value(c, "agents", "auto").contains("not a number"));

    TempDir dir("settings-agents-auto");
    fs::create_directories(dir.path() / "work");
    const Env env = Env::for_checkout(dir.path().string());
    std::ofstream(env.conf) << "TONA_BACKEND='hip'\nTONA_SEQS='2'\nTONA_SEQS_AUTO='0'\n";
    Config loaded = load_config(env);
    EXPECT(!loaded.s.agents_auto && loaded.s.seqs == 2 && get_value(loaded, "agents") == "2");
    EXPECT(set_value(loaded, "agents", "automatic").empty());
    EXPECT(save_config(env, loaded).empty());
    EXPECT(loaded.s.agents_auto && get_value(loaded, "agents") == "automatic");
    const tona::install::Values vals = tona::install::read_values(env.conf);
    EXPECT(vals.contains("TONA_SEQS_AUTO") && vals.at("TONA_SEQS_AUTO") == "1");
    EXPECT(!vals.contains("TONA_SEQS"));

    EXPECT(set_value(loaded, "agents", "1").empty());
    EXPECT(save_config(env, loaded).empty());
    const tona::install::Values fixed = tona::install::read_values(env.conf);
    EXPECT(fixed.contains("TONA_SEQS_AUTO") && fixed.at("TONA_SEQS_AUTO") == "0");
    EXPECT(fixed.contains("TONA_SEQS") && fixed.at("TONA_SEQS") == "1");

    // Non-HIP keeps TONA_SEQS while toggling agents_auto
    Env rel = Env::for_release((dir.path() / "rel").string());
    rel.conf = (dir.path() / "rel.conf").string();
    std::ofstream(rel.conf) << "TONA_BACKEND='cuda'\nTONA_SEQS='2'\nTONA_SEQS_AUTO='0'\n";
    Config cuda = load_config(rel);
    EXPECT(set_value(cuda, "agents", "automatic").empty() && save_config(rel, cuda).empty());
    const tona::install::Values cuda_vals = tona::install::read_values(rel.conf);
    EXPECT(cuda_vals.at("TONA_SEQS_AUTO") == "1" && cuda_vals.at("TONA_SEQS") == "2");
}

}  // namespace

int main() {
    return run("settings_get", [] {
        test_single_shot_use_and_priority_recompute_ram_gb();
        test_models_get_downloads_when_drafter_missing();
        test_settings_rejects_nan_and_inf();
        test_save_settings_creates_missing_api_key();
        test_mac_context_32k_and_auto_rejection();
        test_agents_automatic_and_number();
    });
}
