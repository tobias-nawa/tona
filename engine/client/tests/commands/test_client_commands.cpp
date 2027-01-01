// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The commands without a screen: output, JSON, exit codes, the confirmation of `tona use`, the settings file
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>

#include "client/commands/commands.h"
#include "client/commands/help.h"
#include "client/tests/client_testkit.h"
#include "client/tests/commands_rig.h"
#include "core/config.h"
#include "core/context_plan.h"
#include "core/flow.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/policy/use_policy.h"
#include "core/service/port.h"
#include "core/setup/kv_plan.h"
#include "core/sys.h"
#include "offer/offer.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

// What a server on Apple silicon reports (system_status.cpp): no sysfs, so the graphics fields are -1, and one memory
void test_status_unified_memory() {
    Rig r("cmd-status-mac");
    r.edit_status = [](nlohmann::json& j) {
        j["system"]["gpu"] = {{"vram_used", -1}, {"vram_total", -1}, {"unified", true}};
        j["system"]["ram"] = {{"total", 34.36e9}, {"available", 20e9}};
        j["config"]["vram_gb"] = 21.97;
    };
    EXPECT(r.run({"status"}) == kExitOk);
    EXPECT(has(r.out.str(), "Memory shared by CPU and GPU: Tona 22.0 of 32 GB") &&
           !has(r.out.str(), "Graphics memory"));
    EXPECT(r.run({"status", "--json"}) == kExitOk);
    const nlohmann::json j = nlohmann::json::parse(r.out.str());
    EXPECT(j["memory_bytes"]["unified"] == true && j["memory_bytes"]["tona_gpu"] == 21.97e9);
    // A server that could read no graphics memory and is not on unified memory: no line rather than "-0.0 of -0 GB"
    r.edit_status = [](nlohmann::json& j) { j["system"]["gpu"] = {{"vram_used", -1}, {"vram_total", -1}}; };
    EXPECT(r.run({"status"}) == kExitOk && !has(r.out.str(), "memory") && !has(r.out.str(), "-0"));
}

// The seconds between a failed load and the end of the server: it answers "unloaded" with the load error
void test_status_after_a_failed_load() {
    Rig r("cmd-status-failed");
    r.edit_status = [](nlohmann::json& j) {
        j["ready"] = false, j["state"] = "unloaded", j["error"] = "tensor blk.0 lies outside the file";
    };
    EXPECT(r.run({"status"}) == kExitServerDown);
    EXPECT(has(r.out.str(), "Server: load failed") && has(r.out.str(), "lies outside the file") &&
           !has(r.out.str(), "idle"));
    EXPECT(r.run({"status", "--json"}) == kExitServerDown);
    EXPECT(nlohmann::json::parse(r.out.str())["server"]["state"] == "failed");
}

// #1458: nothing answers and the log of the last start ends in an error: status names it, like the down page
void test_status_after_a_failed_start() {
    Rig r("cmd-status-start-failed");
    r.server_up = false;
    r.svc.start_error = [] { return std::string("Error: cannot listen on 127.0.0.1:8662"); };
    EXPECT(r.run({"status"}) == kExitServerDown && has(r.out.str(), "Server: start failed"));
    EXPECT(has(r.out.str(), "Error: cannot listen on 127.0.0.1:8662"));
    EXPECT(r.run({"status", "--json"}) == kExitServerDown);
    const nlohmann::json j = nlohmann::json::parse(r.out.str());
    EXPECT(j["server"]["state"] == "failed" && j["server"]["error"] == "cannot listen on 127.0.0.1:8662");
    r.svc.start_error = [] { return std::string(); };  // a clean stop: no reason, no "failed"
    EXPECT(r.run({"status"}) == kExitServerDown && has(r.out.str(), "not running") &&
           !has(r.out.str(), "start failed"));
}

void test_status() {
    Rig r("cmd-status");
    EXPECT(r.run({"status"}) == kExitOk);
    EXPECT(has(r.out.str(), "Server: running (http://127.0.0.1:8662)") &&
           has(r.out.str(), "Model: Ornith (ornith-1.5-35b-a3b)") && !has(r.out.str(), "Q4_K_M"));
    EXPECT(has(r.out.str(), "Conversations: 2 (writes 116 tokens/s)"));
    EXPECT(has(r.out.str(), "Graphics memory 14.2 of 16 GB, Tona in main memory 22 GB"));
    EXPECT(r.run({"status", "--json"}) == kExitOk);
    const nlohmann::json j = nlohmann::json::parse(r.out.str());
    EXPECT(j["server"]["state"] == "running" && j["model"]["id"] == "ornith-1.5-35b-a3b" &&
           j["model"]["name"] == "Ornith" && j["conversations"].size() == 3);
    EXPECT(j["decode_tok_s"] == 116 && j["memory_bytes"]["ram_tona"] == 22e9);
    r.server_up = false;
    EXPECT(r.run({"status"}) == kExitServerDown && has(r.out.str(), "not running") &&
           has(r.out.str(), "connection refused"));
    EXPECT(r.run({"status", "--json"}) == kExitServerDown &&
           nlohmann::json::parse(r.out.str())["server"]["state"] == "down");
    EXPECT(r.run({"status", "--bogus"}) == kExitUsage);
}

void test_models() {
    Rig r("cmd-models");
    EXPECT(r.run({"models"}) == kExitOk);
    EXPECT(has(r.out.str(), "Ornith (ornith-1.5-35b-a3b)\tloaded\t21.0 GB") &&
           has(r.out.str(), "Coder (coder-iq1_m)\tinstalled\t55.0 GB"));
    EXPECT(has(r.out.str(), "Bolt (nemotron-bolt-74b-a9b-24gb)\tto download") &&
           has(r.out.str(), "Qwen3.8 27B\tcoming"));
    // A machine too small for Bolt: the row says so, and the json carries it
    r.svc.budget = [] { return tona::install::HwBudget{8, 16, false, true}; };
    EXPECT(r.run({"models"}) == kExitOk);
    EXPECT(has(r.out.str(), "Bolt (nemotron-bolt-74b-a9b-24gb)\tto download, too large (needs ") &&
           !has(r.out.str(), "Coder (coder-iq1_m)\tinstalled\t55.0 GB\n\n"));
    // The json of one model carries both what fits (a small machine) and what a stopped download has fetched
    const auto catalog = r.svc.catalog;
    r.svc.catalog = [catalog] {
        auto c = catalog();
        for (auto& m : c)
            if (m.id == "nemotron-bolt-74b-a9b-24gb" && m.kind == "model") m.partial_bytes = 3'000'000'000;
        return c;
    };
    EXPECT(r.run({"models", "--task", "knowledge", "--json"}) == kExitOk);
    const nlohmann::json both = nlohmann::json::parse(r.out.str());
    EXPECT(both.size() == 1 && both[0]["fits"] == false && both[0]["partial_bytes"] == 3'000'000'000);
    r.svc.catalog = catalog;
    r.svc.budget = nullptr;
    EXPECT(r.run({"models", "--task", "knowledge", "--json"}) == kExitOk);
    const nlohmann::json j = nlohmann::json::parse(r.out.str());
    EXPECT(j.size() == 1 && j[0]["id"] == "nemotron-bolt-74b-a9b-24gb" && j[0]["state"] == "to_download");
    EXPECT(r.run({"models", "--task", "painting"}) == kExitUsage && has(r.err.str(), "known: coding, knowledge"));
}

// tona models rm: the question with the size, --yes, the loaded model and one that is not there
void test_models_rm() {
    Rig r("cmd-models-rm");
    // No terminal and no --yes: nothing is removed
    EXPECT(r.run({"models", "rm", "coder-iq1_m"}) == kExitNeedsConfirm && r.control.calls.empty());
    EXPECT(has(r.err.str(), "--yes"));
    r.ask_with("n");
    EXPECT(r.run({"models", "rm", "coder-iq1_m"}) == kExitNeedsConfirm && r.control.calls.empty());
    r.ask_with("y");
    EXPECT(r.run({"models", "rm", "coder-iq1_m"}) == kExitOk && has(r.question, "55.0 GB"));
    EXPECT(r.control.calls.size() == 1 && r.control.calls[0] == "remove coder-iq1_m");
    EXPECT(has(r.out.str(), "is removed, 55.0 GB freed"));
    r.io.ask = nullptr, r.control.calls.clear();
    EXPECT(r.run({"models", "rm", "coder-iq1_m", "--yes"}) == kExitOk && r.control.calls.size() == 1);
    // The loaded model, a model that is not on the disk, an unknown one
    EXPECT(r.run({"models", "rm", "ornith-1.5-35b-a3b", "--yes"}) == kExitFailed &&
           has(r.err.str(), "loaded model cannot be removed"));
    r.control.calls.clear();
    EXPECT(r.run({"models", "rm", "nemotron-bolt-74b-a9b-24gb", "--yes"}) == kExitOk &&
           has(r.out.str(), "is not on this computer") && r.control.calls.empty());
    EXPECT(r.run({"models", "rm", "gpt-9", "--yes"}) == kExitUsage && r.run({"models", "rm"}) == kExitUsage);
    r.control.remove_error = "in use";
    EXPECT(r.run({"models", "rm", "coder-iq1_m", "--yes"}) == kExitFailed && has(r.err.str(), "in use"));
}

// A task without a model is announced with its note, never an empty list (the real tasks plus one that is coming)
void test_coming_tasks() {
    const tona::offer::ScopedTaskFixture fixture(tona::test::tasks_with_a_coming_one());
    {
        Rig r("cmd-coming");
        r.svc.offer = [] { return build_offer(nullptr); };
        EXPECT(r.run({"models", "--task", "speech"}) == kExitOk && has(r.out.str(), "coming"));
        EXPECT(r.run({"models", "--task", "speech", "--json"}) == kExitOk);
        const nlohmann::json j = nlohmann::json::parse(r.out.str());
        EXPECT(j.size() == 1 && j[0]["status"] == "coming" && j[0]["state"] == "coming" &&
               j[0]["tasks"][0] == "speech");
        EXPECT(!j[0]["coming_note"].get<std::string>().empty());
        EXPECT(has(j[0]["coming_note"].get<std::string>(), "coming"));
    }
}

void test_use() {
    Rig r("cmd-use");
    // Two conversations run and nobody can be asked: exit 4, nothing written, nothing restarted
    EXPECT(r.run({"use", "ornith"}) == kExitNeedsConfirm);
    EXPECT(has(r.err.str(), "2 conversations are running") && has(r.err.str(), "pi") && has(r.err.str(), "Use --yes"));
    EXPECT(r.control.calls.empty() && !fs::exists(r.env.conf));
    // A terminal that is asked and says no
    r.ask_with("n");
    EXPECT(r.run({"use", "ornith"}) == kExitNeedsConfirm && r.control.calls.empty());
    EXPECT(has(r.question, "Restart anyway?"));
    // --yes writes the model into the settings and restarts
    EXPECT(r.run({"use", "Ornith", "--yes"}) == kExitOk);
    EXPECT(r.control.calls == std::vector<std::string>({"restart"}));
    EXPECT(has(r.out.str(), "Switched to Ornith (ornith-1.5-35b-a3b), the server restarts."));
    EXPECT(tona::install::read_values(r.env.conf).contains("TONA_MODEL"));
    // A model that is not on the disk is refused before anything is written or restarted
    r.control.calls.clear();
    EXPECT(r.run({"use", "nemotron-bolt-74b-a9b-24gb", "--yes"}) == kExitFailed && has(r.err.str(), "not installed"));
    EXPECT(r.control.calls.empty());
    EXPECT(r.run({"use", "gpt-9", "--yes"}) == kExitUsage && has(r.err.str(), "tona models"));
    EXPECT(r.run({"use", "qwen3.8 27b", "--yes"}) == kExitUsage);  // a model that is coming cannot be used
    // No conversations, no question
    r.svc.status = [] {
        return parse_status(nlohmann::json::parse(read_text(g_data + "/status-idle.json")), true, "");
    };
    r.io.ask = nullptr;
    EXPECT(r.run({"use", "coder-iq1_m"}) == kExitOk && r.control.calls == std::vector<std::string>({"restart"}));
    // The server is down: the setting is written, nothing is started
    r.control.calls.clear(), r.server_up = false;
    r.svc.status = [] { return parse_status({}, false, "refused"); };
    EXPECT(r.run({"use", "ornith"}) == kExitOk && r.control.calls.empty() && has(r.out.str(), "next server start"));
    EXPECT(r.run({"use", "ornith", "--no-restart"}) == kExitOk);
}

// #1497: after the restart `use` says what `tona start` says: loading, started, or the reason it did not start
void test_use_reports_the_start() {
    Rig r("cmd-use-start");
    r.ask_with("y");
    // The server is alive and has not answered yet: the model is loading
    EXPECT(r.run({"use", "ornith", "--yes"}) == kExitOk);
    EXPECT(has(r.out.str(), "the server restarts.") && has(r.out.str(), "started on port"));
    EXPECT(has(r.out.str(), "the model is loading"));
    // Loaded at once: no loading hint
    start_watch().status = [](const Env&) {
        return parse_status(nlohmann::json::parse(read_text(g_data + "/status-idle.json")), true, "");
    };
    EXPECT(r.run({"use", "ornith", "--yes"}) == kExitOk && has(r.out.str(), "started on port") &&
           !has(r.out.str(), "loading"));
    // The server process is gone: the command fails and says so
    start_watch().status = [](const Env&) { return parse_status({}, false, "refused"); };
    start_watch().ended = [](const Env&) { return true; };
    EXPECT(r.run({"use", "ornith", "--yes"}) == kExitFailed && has(r.out.str(), "the server did not start"));
    // The same for the keys of `config set` that restart the server
    r.svc.status = [] {
        return parse_status(nlohmann::json::parse(read_text(g_data + "/status-decode.json")), true, "");
    };
    EXPECT(r.run({"config", "set", "agents", "1", "--yes"}) == kExitFailed &&
           has(r.out.str(), "agents=1, the server restarts") && has(r.out.str(), "the server did not start"));
}

// The PC's module is injected: the host's own (the Metal module on a Mac) cuts agents and context to its limits
void use_pc_module(Rig& r) {
    r.svc.resolve = [](tona::install::Settings& s) {
        tona::install::resolve_context(&tona::install::hip_gfx1200_module(), s);
    };
}

void test_config_keeps_other_lines() {
    Rig r("cmd-config");
    use_pc_module(r);
    fs::create_directories(fs::path(r.env.conf).parent_path());
    std::ofstream(r.env.conf) << "TONA_CTX=65536\nSOMETHING_ELSE='keep me'\n";
    r.svc.status = [] { return parse_status({}, false, "refused"); };  // down: no restart, only the file
    EXPECT(r.run({"config", "set", "context", "64K"}) == kExitOk);
    EXPECT(has(r.out.str(), "applies at the next start"));  // #1458: the server is down, no restart
    EXPECT(r.run({"config", "get", "context"}) == kExitOk && r.out.str() == "64K\n");
    EXPECT(r.run({"config", "set", "priority", "work"}) == kExitOk);
    EXPECT(r.run({"config", "set", "context", "128K"}) == kExitOk);
    EXPECT(r.run({"config", "get", "priority"}) == kExitOk && r.out.str() == "work\n");
    const std::string text = read_text(r.env.conf);
    EXPECT(has(text, "SOMETHING_ELSE='keep me'") && has(text, "TONA_PRIORITY='work'"));
    EXPECT(has(text, "TONA_CTX='131072'") && !has(text, "TONA_CTX=65536"));
    EXPECT(r.run({"config", "set", "ram_gb", "7"}) == kExitUsage);
    EXPECT(r.run({"config", "set", "agents", "5"}) == kExitUsage &&
           r.run({"config", "set", "agents", "0"}) == kExitUsage);
    EXPECT(r.run({"config", "set", "context", "1M"}) == kExitUsage &&
           has(r.err.str(), "auto|32K|64K|128K|256K"));  // below the table's minimum
    EXPECT(r.run({"config", "set", "nope", "1"}) == kExitUsage && r.run({"config", "get", "nope"}) == kExitUsage);
    EXPECT(r.run({"config", "list"}) == kExitOk && has(r.out.str(), "priority=work") &&
           has(r.out.str(), "context=128K") && has(r.out.str(), "agents=automatic"));
    // The installer's own save keeps the client's keys
    tona::install::Settings s = tona::install::load(r.env.conf, {});
    s.seqs = 3;
    EXPECT(tona::install::save(s, r.env.repo));
    EXPECT(has(read_text(r.env.conf), "TONA_PRIORITY='work'") &&
           has(read_text(r.env.conf), "SOMETHING_ELSE='keep me'"));
    EXPECT(r.run({"config"}) == kExitUsage);
}

void test_config_restart(Rig& r);

// On a Mac module stepped dynamic KV allows up to kMaxAgents and standard context steps, while "auto" stays off
void test_config_mac_limits() {
    Rig r("cmd-config-mac");
    r.svc.resolve = [](tona::install::Settings& s) {
        tona::install::resolve_context(&tona::install::metal_apple_module(), s);
    };
    r.svc.status = [] { return parse_status({}, false, "refused"); };
    EXPECT(r.run({"config", "set", "agents", "3"}) == kExitOk &&
           r.run({"config", "set", "context", "128K"}) == kExitOk);
    const tona::install::Settings s = tona::install::load(r.env.conf, {});
    EXPECT(s.seqs == 3 && s.ctx == 131072 && !s.ctx_auto);
}

// The largest context in whole K that the RAM above the pinned experts holds for all agents (the plan of the setup)
int auto_ctx(const tona::install::Settings& s) {
    const double room = (s.ram_gb - tona::install::model_memory_of(s).pin_all_gb()) * 1e9;
    const double row = tona::install::kv_bytes_per_pos("hip", s.model, s.drafter) * s.seqs;
    const int fit = static_cast<int>(room / row) / tona::install::kContextGrain * tona::install::kContextGrain;
    return std::clamp(fit, tona::install::kContextFloor, 262144);
}

void check_config_agents_automatic(Rig& r) {
    EXPECT(r.run({"config", "get", "agents"}) == kExitOk && r.out.str() == "2\n");
    EXPECT(r.run({"config", "set", "agents", "automatic"}) == kExitOk);
    EXPECT(r.run({"config", "get", "agents"}) == kExitOk && r.out.str() == "automatic\n");
    const tona::install::Settings s = tona::install::load(r.env.conf, {});
    EXPECT(s.agents_auto && has(read_text(r.env.conf), "TONA_SEQS_AUTO='1'"));
}

// agents and context: "auto" is the default and follows agents; a size is exact; a running server restarts like `use`
void test_config_agents_and_context() {
    Rig r("cmd-agents");
    r.svc.resolve = [](tona::install::Settings& s) {
        tona::install::resolve_context(&tona::install::hip_gfx1200_module(), s);
    };
    r.svc.status = [] { return parse_status({}, false, "refused"); };
    EXPECT(r.run({"config", "get", "context"}) == kExitOk && r.out.str() == "auto\n");
    EXPECT(r.run({"config", "get", "agents"}) == kExitOk && r.out.str() == "automatic\n");
    EXPECT(r.run({"config", "set", "ram_gb", "34"}) == kExitOk);
    EXPECT(r.run({"config", "set", "agents", "2"}) == kExitOk);
    tona::install::Settings s = tona::install::load(r.env.conf, {});
    EXPECT(s.ctx_auto && s.ctx == auto_ctx(s) && s.ctx < 262144 && !s.agents_auto &&
           s.seqs ==
               2);  // 34 GB: 256K for two would unpin the experts (needs 2 x 256K x 13,824 B above the pinned 29.95 GB)
    check_config_agents_automatic(r);
    EXPECT(r.run({"config", "set", "agents", "1"}) == kExitOk);
    s = tona::install::load(r.env.conf, {});
    EXPECT(s.ctx_auto && s.ctx == 262144 && s.seqs == 1 && has(read_text(r.env.conf), "TONA_CTX_AUTO='1'"));
    EXPECT(r.run({"config", "set", "context", "64K"}) == kExitOk && r.run({"config", "set", "agents", "4"}) == kExitOk);
    s = tona::install::load(r.env.conf, {});
    EXPECT(!s.ctx_auto && s.ctx == 65536 && s.seqs == 4);  // a size stays whatever the agents are
    EXPECT(r.run({"config", "set", "context", "auto"}) == kExitOk);
    s = tona::install::load(r.env.conf, {});
    EXPECT(s.ctx_auto && s.ctx == auto_ctx(s) &&
           s.ctx >= 65536);  // 34 GB, 4 agents: at least 64K fits besides the experts
    EXPECT(r.control.calls.empty());
    test_config_restart(r);
}

// A running server restarts like `tona use`: with conversations it asks first
void test_config_restart(Rig& r) {
    r.server_up = true;
    r.svc.status = [] {
        return parse_status(nlohmann::json::parse(read_text(g_data + "/status-decode.json")), true, "");
    };
    EXPECT(r.run({"config", "set", "agents", "1"}) == kExitNeedsConfirm && r.control.calls.empty());
    EXPECT(r.run({"config", "set", "agents", "1", "--yes"}) == kExitOk && r.control.calls.size() == 1 &&
           has(r.out.str(), "agents=1, the server restarts"));
    EXPECT(r.run({"config", "set", "context", "128K", "--no-restart"}) == kExitOk && r.control.calls.size() == 1);
    EXPECT(r.run({"config", "set", "port", "9001"}) == kExitOk &&
           r.control.calls.size() == 1);  // other keys: no restart
}

// tona licence: name, link and condition of a known model, from the name or the id; an unknown one is a usage error
void test_licence_command() {
    Rig r("cmd-licence");
    EXPECT(r.run({"licence", "coder-iq1_m"}) == kExitOk && has(r.out.str(), "License: Qwen Community License 1.0"));
    EXPECT(has(r.out.str(), "Text: https://") && has(r.out.str(), "Condition: ") && has(r.out.str(), "not downloaded"));
    EXPECT(r.run({"license", "Coder"}) == kExitOk && has(r.out.str(), "Qwen Community License 1.0"));
    EXPECT(r.run({"licence", "nope"}) == kExitUsage && has(r.err.str(), "unknown model 'nope'"));
    EXPECT(r.run({"licence"}) == kExitOk && has(r.out.str(), "MIT License"));
}

// tona accept: nothing to accept without a use policy; an unknown model or no argument is a usage error
void test_accept_command() {
    Rig r("cmd-accept");
    EXPECT(r.run({"accept", "coder-iq1_m"}) == kExitOk && has(r.out.str(), "has no use policy"));
    EXPECT(r.run({"accept", "nope"}) == kExitUsage && has(r.err.str(), "unknown model 'nope'"));
    EXPECT(r.run({"accept"}) == kExitUsage && is_command("accept"));
}

// With a policy: `licence` names it and `accept` reaches for the page; an address that refuses records nothing
void test_policy_commands() {
    tona::install::set_policy_source([](const tona::install::CatalogEntry& e) {
        return e.id == "coder-iq1_m" ? tona::install::UsePolicy{"Test policy", "https://127.0.0.1:1/policy", "", ""}
                                     : tona::install::UsePolicy{};
    });
    Rig r("cmd-policy");
    EXPECT(r.run({"licence", "coder-iq1_m"}) == kExitOk && has(r.out.str(), "Use policy: Test policy"));
    EXPECT(has(r.out.str(), "tona accept coder-iq1_m"));
    EXPECT(r.run({"accept", "coder-iq1_m"}) == kExitFailed && has(r.err.str(), "tona: "));
    EXPECT(!fs::exists(r.dir.path() / "work" / "models" / "coder-iq1_m" / tona::install::kPolicyFile));
    tona::install::set_policy_source({});
}

void test_doctor_and_dispatch() {
    Rig r("cmd-doctor");
    EXPECT(r.run({"doctor"}) == kExitWarnings);
    EXPECT(has(r.out.str(), "ok    binaries") &&
           has(r.out.str(), "warn  port  8662 busy  -> tona config set port 8663"));
    EXPECT(r.run({"doctor", "--json"}) == kExitWarnings && nlohmann::json::parse(r.out.str()).size() == 2);
    r.svc.doctor = [](const tona::install::Settings&) { return std::vector<Check>{{"binaries", true, "x", ""}}; };
    EXPECT(r.run({"doctor"}) == kExitOk);
    EXPECT(r.run({"help"}) == kExitOk && has(r.out.str(), "exit codes: 0 ok"));
    EXPECT(r.run({"help", "start"}) == kExitOk && r.out.str() == command_usage("start"));  // as tona start --help
    EXPECT(r.run({}) == kExitUsage);
    EXPECT(r.run({"frobnicate"}) == kExitUsage && has(r.err.str(), "unknown command 'frobnicate'"));
    EXPECT(is_command("status") && is_command("doctor") && !is_command("claude") && !is_command("--url"));
}

void test_doctor_checks_pure() {
    Facts f;
    f.server_binary = "/x/tona-server", f.server_binary_exists = true, f.toolchain_needed = true,
    f.toolchain_exists = true;
    f.model_id = "coder-iq1_m", f.drafter_id = "mtp-q8_0", f.model_present = true, f.drafter_present = true;
    f.port = 8662, f.port_state = PortState::Ours, f.unit_state = "active", f.ram_total_gb = 64, f.vram_total_gb = 16;
    f.ram_limit_gb = 58, f.vram_limit_gb = 14.5;
    for (const Check& c : run_checks(f)) EXPECT(c.ok);
    f.drafter_present = false, f.port_state = PortState::Busy, f.unit_state = "failed", f.ram_limit_gb = 62;
    f.server_binary_exists = false;
    int bad = 0;
    for (const Check& c : run_checks(f)) {
        bad += !c.ok;
        EXPECT(c.ok == c.fix.empty());  // every warning names its fix, an ok line names none
    }
    EXPECT(bad == 5);  // binaries, models, port, unit, ram
    // A drafter whose files are there but do not check out is incomplete, not missing; the fix is the same download
    f.drafter_damaged = true;
    for (const Check& c : run_checks(f))
        if (c.name == "models") EXPECT(has(c.detail, "drafter incomplete") && !has(c.detail, "missing") && !c.ok);
}

// The ROCm toolchain check belongs to the HIP backend; paths print with one separator
void test_doctor_windows_facts() {
    EXPECT(toolchain_needed(false, &tona::install::hip_gfx1200_module()));
    EXPECT(!toolchain_needed(true, &tona::install::hip_gfx1200_module()));
    EXPECT(!toolchain_needed(false, &tona::install::metal_apple_module()));
    EXPECT(!toolchain_needed(false, nullptr));  // an NVIDIA machine has no module yet
    EXPECT(tona::install::with_separator("C:\\tona/work/profile/x.bin", '\\') == "C:\\tona\\work\\profile\\x.bin");
    EXPECT(tona::install::with_separator("C:\\tona/work", '/') == "C:/tona/work");
    Facts f;
    f.server_binary_exists = true, f.toolchain_needed = false, f.model_present = true, f.drafter_present = true;
    for (const Check& c : run_checks(f)) EXPECT(c.name != "toolchain");
    TempDir dir("cmd-doctor-facts");
    tona::install::Settings s;
    s.model = "coder-iq1_m", s.port = 1;  // closed port: avoids probing a running local server
    const Facts co = gather_facts(Env::for_checkout(dir.path().string()), s);
    EXPECT(!co.release && has(co.toolchain_path, "hipconfig") && has(co.profile_path, "coder-iq1_m.bin"));
    const Facts rel = gather_facts(Env::for_release(dir.path().string()), s);
    EXPECT(rel.release && !rel.toolchain_needed && rel.profile_needed && !rel.profile_exists &&
           has(rel.profile_path, "profiles") && has(rel.profile_path, "coder-iq1_m.bin"));
}

}  // namespace

int main(int argc, char** argv) {
    g_data = argc > 1 ? argv[1] : ".";
    return run("client_commands", [] {
        test_doctor_windows_facts();
        test_status();
        test_status_after_a_failed_load();
        test_status_after_a_failed_start();
        test_status_unified_memory();
        test_models();
        test_models_rm();
        test_coming_tasks();
        test_use();
        test_use_reports_the_start();
        test_config_keeps_other_lines();
        test_config_agents_and_context();
        test_config_mac_limits();
        test_licence_command();
        test_accept_command();
        test_policy_commands();
        test_doctor_and_dispatch();
        test_doctor_checks_pure();
    });
}
