// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for live model switching (`tona use` via POST /admin/switch + restart fallback), live_switch_model HTTP
// client, server_models multi-model discovery, and plan_foreground models-catalog generation.
#include <atomic>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

#include "base/io/httplib_include.h"
#include "client/agents/agent_server.h"
#include "client/commands/commands.h"
#include "client/commands/manage_cmd.h"
#include "client/commands/service_cmd.h"
#include "client/foreground.h"
#include "client/tests/client_testkit.h"
#include "core/catalog.h"
#include "core/config.h"
#include "core/policy/use_policy.h"
#include "core/sys.h"
#include "core/unit.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {

struct FakeControl : Control {
    std::vector<std::string> calls;
    std::string start() override { return calls.emplace_back("start"), ""; }
    std::string stop() override { return calls.emplace_back("stop"), ""; }
    std::string restart() override { return calls.emplace_back("restart"), ""; }
    std::string download(const std::string&, const std::string&, const LineFn&) override { return ""; }
    std::string remove(const std::string&) override { return ""; }
};

void test_use_live_switch_and_fallback(const std::string& data_dir) {
    TempDir dir("live-use");
    fs::create_directories(dir.path() / "work");
    Env env = Env::for_checkout(dir.path().string());
    FakeControl control;
    Services svc;
    svc.control = &control;
    svc.status = [&] { return parse_status(json::parse(read_text(data_dir + "/status-decode.json")), true, ""); };
    svc.catalog = [] { return test_catalog(); };
    svc.offer = [] { return test_offer(); };
    std::ostringstream out, err;
    Io io{&out, &err, nullptr};

    // Write initial config with explicit ctx (so only the model changes)
    tona::install::Settings init = load_settings(env);
    init.ctx_auto = false;
    init.ctx = 131072;
    init.seqs = 2;
    EXPECT(save_settings(env, init).empty());

    // Live switch succeeds even while conversations are running: zero restart, settings persisted
    std::vector<std::string> live_calls;
    svc.live_switch = [&](const std::string& id) {
        live_calls.push_back(id);
        return LiveSwitchResult{LiveSwitchStatus::Switched, {}};
    };
    EXPECT(run_command({"use", "ornith"}, env, svc, io) == kExitOk);
    EXPECT(live_calls == std::vector<std::string>{"ornith-1.5-35b-a3b"});
    EXPECT(control.calls.empty());
    EXPECT(has(out.str(), "Switched to Ornith (ornith-1.5-35b-a3b) live (no server restart)."));
    EXPECT(tona::install::read_values(env.conf).contains("TONA_MODEL"));

    // Live switch failure returns kExitFailed without restarting
    out.str(""), err.str("");
    svc.live_switch = [](const std::string&) { return LiveSwitchResult{LiveSwitchStatus::Failed, "load failed"}; };
    EXPECT(run_command({"use", "coder-iq1_m"}, env, svc, io) == kExitFailed);
    EXPECT(has(err.str(), "load failed") && control.calls.empty());

    // Unsupported live switch falls back cleanly to restart confirmation / restart
    out.str(""), err.str("");
    svc.live_switch = [](const std::string&) { return LiveSwitchResult{LiveSwitchStatus::Unsupported, {}}; };
    EXPECT(run_command({"use", "coder-iq1_m"}, env, svc, io) == kExitNeedsConfirm);
    EXPECT(control.calls.empty());
    out.str(""), err.str("");
    EXPECT(run_command({"use", "coder-iq1_m", "--yes"}, env, svc, io) == kExitOk);
    EXPECT(control.calls == std::vector<std::string>{"restart"});
    EXPECT(has(out.str(), "Switched to Coder (coder-iq1_m), the server restarts."));
}

void test_live_switch_http_and_server_models() {
    httplib::Server svr;
    std::atomic<int> mode{0};
    std::string got_auth;
    svr.Post("/admin/switch", [&](const httplib::Request& req, httplib::Response& res) {
        got_auth = req.get_header_value("Authorization");
        const int m = mode.load();
        if (m == 0) {
            res.status = 200;
            res.set_content(R"({"status":"switched","model":"ornith-1.5-35b-a3b","loaded":true})", "application/json");
        } else if (m == 1) {
            res.status = 404;
            res.set_content(R"({"error":"model not found"})", "application/json");
        } else {
            res.status = 503;
            res.set_content(R"({"error":"out of vram"})", "application/json");
        }
    });
    svr.Get("/v1/models", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(
            R"({"object":"list","data":[
                {"id":"coder-iq1_m","display_name":"Coder","loaded":false,"active":false,"meta":{"n_ctx":262144},"vision":{"encoder":true}},
                {"id":"ornith-1.5-35b-a3b","display_name":"Ornith 1.5","loaded":true,"active":true,"meta":{"n_ctx":131072},"vision":{"encoder":false}}
            ]})",
            "application/json");
    });
    const int port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    TempDir dir("live-http");
    const fs::path key_file = dir.path() / "api-key";
    std::ofstream(key_file) << "test-secret-key-12345\n";
    Env env = Env::for_checkout(dir.path().string());
    env.port = port;
    fs::create_directories(fs::path(env.conf).parent_path());
    std::ofstream(env.conf) << "TONA_API_KEY_FILE=" << key_file.string() << "\n";

    const LiveSwitchResult r0 = live_switch_model(env, "ornith-1.5-35b-a3b");
    EXPECT(r0.status == LiveSwitchStatus::Switched && got_auth == "Bearer test-secret-key-12345");
    mode = 1;
    EXPECT(live_switch_model(env, "missing").status == LiveSwitchStatus::Unsupported);
    mode = 2;
    const LiveSwitchResult r2 = live_switch_model(env, "ornith-1.5-35b-a3b");
    EXPECT(r2.status == LiveSwitchStatus::Failed && r2.error == "out of vram");

    // server_models returns all registered models and server_model_names picks the active one
    const std::vector<AgentModel> models = server_models(port, "test-secret-key-12345");
    EXPECT(models.size() == 2);
    EXPECT(models[0].id == "coder-iq1_m" && models[0].n_ctx == 262144 && models[0].vision && !models[0].active);
    EXPECT(models[1].id == "ornith-1.5-35b-a3b" && models[1].n_ctx == 131072 && !models[1].vision && models[1].active);
    std::string active_id, active_name;
    server_model_names(port, "test-secret-key-12345", active_id, active_name);
    EXPECT(active_id == "ornith-1.5-35b-a3b" && active_name == "Ornith 1.5");
    EXPECT(!server_reads_images(port, "test-secret-key-12345"));

    svr.stop();
    th.join();
}

bool has_flag_value(const std::vector<std::string>& argv, const std::string& flag, const std::string& value) {
    for (size_t i = 0; i + 1 < argv.size(); ++i)
        if (argv[i] == flag && argv[i + 1] == value) return true;
    return false;
}

std::string flag_value(const std::vector<std::string>& argv, const std::string& flag) {
    for (size_t i = 0; i + 1 < argv.size(); ++i)
        if (argv[i] == flag) return argv[i + 1];
    return {};
}

bool has_env_value(const std::vector<std::pair<std::string, std::string>>& env, const std::string& key,
                   const std::string& value) {
    for (const auto& [k, v] : env)
        if (k == key && v == value) return true;
    return false;
}

void test_plan_foreground_writes_models_catalog() {
    TempDir dir("fg-catalog");
    Env rel = Env::for_release((dir.path() / "root").string());
    rel.conf = (dir.path() / "tona.conf").string();
    rel.state_dir = (dir.path() / "state").string();

    for (const char* id : {"coder-iq1_m", "ornith-1.5-35b-a3b", "ornith-1.5-35b-a3b-mmproj", "parakeet-ultra",
                           "cohere-transcribe-2.0"}) {
        const tona::install::CatalogEntry* e = tona::install::find_entry(id);
        EXPECT(e != nullptr);
        const fs::path f = tona::install::model_dir(rel.models_dir, *e) / e->files[0].name();
        fs::create_directories(f.parent_path());
        std::ofstream(f) << "x";
    }

    tona::install::Settings s;
    s.model = "coder-iq1_m";
    EXPECT(save_settings(rel, s).empty());

    const ForegroundPlan p = plan_foreground(rel);
    EXPECT(p.error.empty());
    const std::string cat_path = flag_value(p.launch.argv, "--models-catalog");
    EXPECT(!cat_path.empty() && fs::exists(cat_path));
    EXPECT(has_flag_value(p.launch.argv, "--models-dir", rel.models_dir));
    EXPECT(has_env_value(p.launch.env, "TONA_MODELS_DIR", rel.models_dir));
    const json doc = json::parse(read_text(cat_path));
    EXPECT(doc.contains("version") && doc["version"] == 1);
    EXPECT(doc["models"].size() == 2);
    for (const auto& entry : doc["models"]) {
        EXPECT(entry.contains("task") && entry["task"].is_string() && !entry["task"].get<std::string>().empty());
        EXPECT(entry.contains("tasks") && entry["tasks"].is_array() && !entry["tasks"].empty());
        if (entry["id"] == "ornith-1.5-35b-a3b")
            EXPECT(entry.contains("mmproj_path") && entry["mmproj_path"].get<std::string>().contains("mmproj-Ornith"));
        else
            EXPECT(!entry.contains("mmproj_path"));
    }
}

void test_custom_models_dir_and_audio_use_refused() {
    TempDir dir("custom-mdir");
    const fs::path custom_models = dir.path() / "mnt-models";
    const fs::path custom_cache = dir.path() / "mnt-cache";
    const tona::install::CatalogEntry* coder = tona::install::find_entry("coder-iq1_m");
    EXPECT(coder != nullptr);
    const fs::path coder_file = tona::install::model_dir(custom_models.string(), *coder) / coder->files[0].name();
    fs::create_directories(coder_file.parent_path());
    std::ofstream(coder_file) << "x";

    Env rel = Env::for_release((dir.path() / "root").string());
    rel.conf = (dir.path() / "tona.conf").string();
    rel.state_dir = (dir.path() / "state").string();
    tona::install::Settings s;
    s.model = "coder-iq1_m";
    s.models_dir = custom_models.string();
    s.cache_dir = custom_cache.string();
    EXPECT(save_settings(rel, s).empty());

    const ForegroundPlan p = plan_foreground(rel);
    EXPECT(p.error.empty());
    bool got_dir = false, got_cache = false;
    for (size_t i = 0; i + 1 < p.launch.argv.size(); i++)
        if (p.launch.argv[i] == "--models-dir" && p.launch.argv[i + 1] == custom_models.string()) got_dir = true;
    for (const auto& [k, v] : p.launch.env)
        if (k == "TONA_PROMPT_CACHE" && v == custom_cache.string()) got_cache = true;
    EXPECT(got_dir && got_cache);

    // `tona use` and `prepare_switch` must refuse audio models cleanly.
    const std::string sw_err = prepare_switch(rel, {}, "parakeet-ultra");
    EXPECT(!sw_err.empty() && sw_err.contains("tona transcribe"));
    std::ostringstream out, err;
    Io io{&out, &err, nullptr};
    Services svc;
    Offer offer = test_offer();
    ModelCard cohere = card("cohere-transcribe-2.0", "Cohere Transcribe 2.0", 2.4, {});
    cohere.tasks = {"transcription"};
    offer.cards.push_back(cohere);
    svc.offer = [&] { return offer; };
    EXPECT(run_command({"use", "cohere-transcribe-2.0"}, rel, svc, io) == kExitUsage);
    EXPECT(err.str().contains("tona transcribe"));
}

void test_plan_foreground_audio_only_and_policy_gate() {
    TempDir dir("fg-audio-policy");
    Env rel = Env::for_release((dir.path() / "root").string());
    rel.conf = (dir.path() / "tona.conf").string();
    rel.state_dir = (dir.path() / "state").string();
    rel.no_systemd = true;

    tona::install::Settings empty_s;
    empty_s.model.clear();
    EXPECT(save_settings(rel, empty_s).empty());

    // Neither LLM nor audio model installed -> "no model configured; run tona setup"
    const ForegroundPlan p_none = plan_foreground(rel);
    EXPECT(p_none.error == "no model configured; run tona setup");

    // Install audio model only -> audio-only startup succeeds without positional MODEL.gguf
    const tona::install::CatalogEntry* asr = tona::install::find_entry("parakeet-ultra");
    EXPECT(asr != nullptr);
    const fs::path asr_file = tona::install::model_dir(rel.models_dir, *asr) / asr->files[0].name();
    fs::create_directories(asr_file.parent_path());
    std::ofstream(asr_file) << "x";

    struct PolicyGuard {
        ~PolicyGuard() { tona::install::set_policy_source({}); }
    } pg;
    tona::install::set_policy_source([](const tona::install::CatalogEntry& e) {
        if (e.id == "coder-iq1_m") return tona::install::UsePolicy{"Test Policy", "https://example.invalid/p", "", ""};
        return tona::install::UsePolicy{};
    });

    const ForegroundPlan p_audio = plan_foreground(rel);
    EXPECT(p_audio.error.empty());
    EXPECT(p_audio.launch.argv.size() >= 2 && p_audio.launch.argv[1].starts_with("--"));
    EXPECT(has_flag_value(p_audio.launch.argv, "--models-dir", rel.models_dir));
    EXPECT(flag_value(p_audio.launch.argv, "--models-catalog").empty());

    // Configured LLM with unaccepted use policy is blocked in plan_foreground and tona start/restart
    const tona::install::CatalogEntry* coder = tona::install::find_entry("coder-iq1_m");
    EXPECT(coder != nullptr);
    tona::install::Settings llm_s;
    llm_s.model = "coder-iq1_m";
    EXPECT(save_settings(rel, llm_s).empty());
    // The acceptance record lives in the model folder: with the files gone the start says so, not "not accepted"
    std::ostringstream gone_out;
    EXPECT(run_service_command(rel, "start", gone_out) == 1 && gone_out.str().contains("the model files are missing"));
    EXPECT(!gone_out.str().contains("not accepted") && plan_foreground(rel).error.contains("tona setup"));
    const fs::path coder_dir = tona::install::model_dir(rel.models_dir, *coder);
    fs::create_directories(coder_dir);
    for (const tona::install::ModelFile& f : coder->files) std::ofstream(coder_dir / f.name()) << "x";

    const ForegroundPlan p_blocked = plan_foreground(rel);
    EXPECT(!p_blocked.error.empty() && p_blocked.error.contains("not accepted"));
    std::ostringstream start_out, restart_out;
    EXPECT(run_service_command(rel, "start", start_out) == 1 && start_out.str().contains("not accepted"));
    EXPECT(run_service_command(rel, "restart", restart_out) == 1 && restart_out.str().contains("not accepted"));

    // SystemControl::restart() checks the policy gate before running stop() (which would fail on missing launcher)
    const std::unique_ptr<Control> ctl = system_control(rel);
    const std::string ctl_err = ctl->restart();
    EXPECT(ctl_err.contains("not accepted") && !ctl_err.contains("stop failed"));
}

void test_uninstall_custom_models_dir() {
    TempDir dir("uninstall-custom-models");
    const fs::path fake_home = dir.path() / "home";
    fs::create_directories(fake_home);
    set_home(fake_home);
    FakeControl ctl;

    // Unsafe custom TONA_MODELS_DIR (home dir) is refused before removing the installation
    {
        const fs::path root = dir.path() / "root-unsafe";
        fs::create_directories(root / "versions/0.0.1");
        Env env = Env::for_release(root.string());
        env.no_systemd = true;
        env.state_dir = (dir.path() / "state-unsafe").string();
        env.conf = (dir.path() / "cfg-unsafe/tona.conf").string();
        env.models_dir = fake_home.string();
        env.port = 1;
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes", "--models"}, io) == kExitFailed);
        EXPECT(err.str().contains("unsafe models directory") && fs::exists(root / "versions/0.0.1"));
    }

    // Unsafe custom TONA_MODELS_DIR (parent of root, root itself, or parent of config/state) is refused
    {
        const fs::path shared_parent = dir.path() / "shared-local";
        const fs::path root = shared_parent / "tona";
        const fs::path sibling = shared_parent / "other-app.dat";
        const fs::path cfg_parent = dir.path() / "cfg-root";
        const fs::path state_parent = dir.path() / "state-root";
        fs::create_directories(root / "versions/0.0.1");
        fs::create_directories(cfg_parent / "tona");
        fs::create_directories(state_parent / "tona");
        std::ofstream(sibling) << "keep";
        Env env = Env::for_release(root.string());
        env.no_systemd = true;
        env.state_dir = (state_parent / "tona").string();
        env.conf = (cfg_parent / "tona/tona.conf").string();
        env.port = 1;
        for (const fs::path& bad : {shared_parent, root, cfg_parent, state_parent}) {
            env.models_dir = bad.string();
            std::ostringstream out, err;
            Io io{&out, &err, nullptr};
            EXPECT(run_uninstall(env, ctl, {"--yes", "--models"}, io) == kExitFailed);
            EXPECT(err.str().contains("unsafe models directory"));
            EXPECT(fs::exists(root / "versions/0.0.1") && fs::exists(sibling));
        }
    }

    // Safe custom TONA_MODELS_DIR outside root is removed when --models is passed
    {
        const fs::path root = dir.path() / "root-custom";
        const fs::path ext_models = dir.path() / "external-models";
        fs::create_directories(root / "versions/0.0.1");
        const std::string id = tona::install::embedded_catalog().front().id;
        fs::create_directories(ext_models / id);
        std::ofstream(ext_models / id / "model.gguf") << "x";
        std::ofstream(ext_models / id / "model.gguf.sha256ok") << "{}";
        Env env = Env::for_release(root.string());
        env.no_systemd = true;
        env.state_dir = (dir.path() / "state-custom").string();
        env.conf = (dir.path() / "cfg-custom/tona.conf").string();
        env.models_dir = ext_models.string();
        env.port = 1;
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes", "--models"}, io) == kExitOk);
        EXPECT(!fs::exists(ext_models) && !fs::exists(root) && out.str().contains("with the models"));
    }
}

void test_uninstall_preserves_custom_models_inside_root() {
    TempDir dir("uninstall-custom-inside");
    const fs::path fake_home = dir.path() / "home";
    fs::create_directories(fake_home);
    set_home(fake_home);
    FakeControl ctl;

    // Direct child custom models directory inside root is preserved without --models
    {
        const fs::path root = dir.path() / "root-direct";
        const fs::path model_file = root / "custom-models/parakeet-ultra/model.gguf";
        fs::create_directories(root / "versions/0.0.1");
        fs::create_directories(model_file.parent_path());
        std::ofstream(model_file) << "weights";
        Env env = Env::for_release(root.string());
        env.no_systemd = true;
        env.state_dir = (dir.path() / "state-direct").string();
        env.conf = (dir.path() / "cfg-direct/tona.conf").string();
        env.models_dir = (root / "custom-models").string();
        env.port = 1;
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
        EXPECT(!fs::exists(root / "versions") && fs::exists(model_file));
    }

    // Nested custom models directory inside root keeps its ancestors while removing sibling files
    {
        const fs::path root = dir.path() / "root-nested";
        const fs::path model_file = root / "sub/custom-models/parakeet-ultra/model.gguf";
        const fs::path sibling_file = root / "sub/sibling.txt";
        fs::create_directories(root / "versions/0.0.1");
        fs::create_directories(model_file.parent_path());
        std::ofstream(model_file) << "weights";
        std::ofstream(sibling_file) << "stale";
        Env env = Env::for_release(root.string());
        env.no_systemd = true;
        env.state_dir = (dir.path() / "state-nested").string();
        env.conf = (dir.path() / "cfg-nested/tona.conf").string();
        env.models_dir = (root / "sub/custom-models").string();
        env.port = 1;
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
        EXPECT(!fs::exists(root / "versions") && !fs::exists(sibling_file) && fs::exists(model_file));
    }
}

void test_uninstall_preserves_app_workspace() {
    TempDir dir("uninstall-app-data");
    const fs::path fake_home = dir.path() / "home";
    fs::create_directories(fake_home);
    set_home(fake_home);
    FakeControl ctl;

    auto make_install = [&](const std::string& name, Env& env) {
        const fs::path root = dir.path() / name;
        fs::create_directories(root / "versions/0.0.1/bin");
        fs::create_directories(root / "models/coder");
        fs::create_directories(root / "app/notes");
        std::ofstream(root / "models/coder/m.gguf") << "weights";
        std::ofstream(root / "app/notes/keep.md") << "# Keep\n";
        std::ofstream(root / "app/todos.db") << "sqlite";
#ifndef _WIN32
        fs::create_directory_symlink("versions/0.0.1", root / "current");
#endif
        env = Env::for_release(root.string());
        env.no_systemd = true;
        env.state_dir = (dir.path() / ("state-" + name)).string();
        env.conf = (dir.path() / ("cfg-" + name) / "tona.conf").string();
        env.models_dir = (root / "models").string();
        env.port = 1;
        return root;
    };

    // Without --models: app workspace and models both survive, installation files are deleted
    {
        Env env;
        const fs::path root = make_install("root-keep", env);
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {}, io) == kExitNeedsConfirm && err.str().contains("App data and models stay."));
        out.str(""), err.str("");
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
        EXPECT(!fs::exists(root / "versions") && !fs::exists(root / "current"));
        EXPECT(fs::exists(root / "models/coder/m.gguf"));
        EXPECT(fs::exists(root / "app/notes/keep.md") && fs::exists(root / "app/todos.db"));
        EXPECT(out.str().contains("the models stay in") && out.str().contains("app data stays in"));
    }

    // With --models: models are deleted, but app workspace still survives
    {
        Env env;
        const fs::path root = make_install("root-with-models", env);
        std::ostringstream out, err;
        Io io{&out, &err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes", "--models"}, io) == kExitOk);
        EXPECT(!fs::exists(root / "versions") && !fs::exists(root / "current") && !fs::exists(root / "models"));
        EXPECT(fs::exists(root / "app/notes/keep.md") && fs::exists(root / "app/todos.db"));
        EXPECT(out.str().contains("with the models") && out.str().contains("app data stays in"));
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string data_dir = argc > 1 ? argv[1] : "";
    return run("live_switch", [&] {
        test_use_live_switch_and_fallback(data_dir);
        test_live_switch_http_and_server_models();
        test_plan_foreground_writes_models_catalog();
        test_custom_models_dir_and_audio_use_refused();
        test_plan_foreground_audio_only_and_policy_gate();
        test_uninstall_custom_models_dir();
        test_uninstall_preserves_custom_models_inside_root();
        test_uninstall_preserves_app_workspace();
    });
}
