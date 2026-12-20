// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The commands without a screen: output, JSON, exit codes, the confirmation of `tona use`, the settings file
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
#include "core/module.h"
#include "core/policy/use_policy.h"
#include "core/port.h"
#include "core/sys.h"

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
    EXPECT(r.run({"models", "--task", "knowledge", "--json"}) == kExitOk);
    const nlohmann::json j = nlohmann::json::parse(r.out.str());
    EXPECT(j.size() == 1 && j[0]["id"] == "nemotron-bolt-74b-a9b-24gb" && j[0]["state"] == "to_download");
    EXPECT(r.run({"models", "--task", "painting"}) == kExitUsage && has(r.err.str(), "known: coding, knowledge"));
}

// A task without a model is announced with its note, never an empty list (the real offer data)
void test_coming_tasks() {
    {
        Rig r("cmd-coming");
        r.svc.offer = [] { return build_offer(nullptr); };
        EXPECT(r.run({"models", "--task", "documents"}) == kExitOk && has(r.out.str(), "coming"));
        EXPECT(r.run({"models", "--task", "documents", "--json"}) == kExitOk);
        const nlohmann::json j = nlohmann::json::parse(r.out.str());
        EXPECT(j.size() == 1 && j[0]["status"] == "coming" && j[0]["state"] == "coming" &&
               j[0]["tasks"][0] == "documents");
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
           has(r.out.str(), "context=128K") && has(r.out.str(), "agents=2"));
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

// agents and context: "auto" is the default and follows agents; a size is exact; a running server restarts like `use`
void test_config_agents_and_context() {
    Rig r("cmd-agents");
    r.svc.resolve = [](tona::install::Settings& s) {
        tona::install::resolve_context(&tona::install::hip_gfx1200_module(), s);
    };
    r.svc.status = [] { return parse_status({}, false, "refused"); };
    EXPECT(r.run({"config", "get", "context"}) == kExitOk && r.out.str() == "auto\n");
    EXPECT(r.run({"config", "get", "agents"}) == kExitOk && r.out.str() == "2\n");
    EXPECT(r.run({"config", "set", "ram_gb", "38"}) == kExitOk);
    EXPECT(r.run({"config", "set", "agents", "2"}) == kExitOk);
    tona::install::Settings s = tona::install::load(r.env.conf, {});
    EXPECT(s.ctx_auto && s.ctx == 131072 && s.seqs == 2);  // 256K for two would leave the experts unpinned at 38 GB
    EXPECT(r.run({"config", "set", "agents", "1"}) == kExitOk);
    s = tona::install::load(r.env.conf, {});
    EXPECT(s.ctx_auto && s.ctx == 262144 && s.seqs == 1 && has(read_text(r.env.conf), "TONA_CTX_AUTO='1'"));
    EXPECT(r.run({"config", "set", "context", "64K"}) == kExitOk && r.run({"config", "set", "agents", "4"}) == kExitOk);
    s = tona::install::load(r.env.conf, {});
    EXPECT(!s.ctx_auto && s.ctx == 65536 && s.seqs == 4);  // a size stays whatever the agents are
    EXPECT(r.run({"config", "set", "context", "auto"}) == kExitOk);
    s = tona::install::load(r.env.conf, {});
    EXPECT(s.ctx_auto && s.ctx == 65536);  // 38 GB, 4 agents: 64K fits besides the experts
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
    EXPECT(r.run({"licence", "coder-iq1_m"}) == kExitOk && has(r.out.str(), "Licence: Qwen Community License 1.0"));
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

// The offer of the test with a licence on Bolt, the model that is not on the disk
void licence_on_bolt(Rig& r) {
    r.svc.offer = [] {
        tona::client::Offer o = test_offer();
        for (auto& c : o.cards)
            if (c.id == "nemotron-bolt-74b-a9b-24gb")
                c.license_name = "NVIDIA Open Model License", c.license_url = "https://example.org/licence",
                c.license_note = "Commercial use allowed";
        return o;
    };
}

void test_models_get() {
    Rig r("cmd-models-get");
    licence_on_bolt(r);
    const std::string bolt = "nemotron-bolt-74b-a9b-24gb";
    // No terminal and no --yes: the licence is shown, nothing is fetched
    EXPECT(r.run({"models", "get", "Bolt"}) == kExitNeedsConfirm && r.control.calls.empty());
    EXPECT(has(r.out.str(), "NVIDIA Open Model License") && has(r.out.str(), "Commercial use allowed"));
    EXPECT(has(r.err.str(), "--yes"));
    // The user says no, then yes
    r.ask_with("n");
    EXPECT(r.run({"models", "get", bolt}) == kExitNeedsConfirm && r.control.calls.empty());
    r.ask_with("y");
    EXPECT(r.run({"models", "get", bolt}) == kExitOk && has(r.question, "Bolt"));
    EXPECT(r.control.calls.size() == 1 && r.control.calls[0].starts_with("download " + bolt));
    EXPECT(has(r.out.str(), "fetching " + bolt + " 50 %") && has(r.out.str(), "is downloaded"));
    // --yes needs no question
    r.io.ask = nullptr, r.control.calls.clear();
    EXPECT(r.run({"models", "get", bolt, "--yes"}) == kExitOk && r.control.calls.size() == 1);
    // A failed download is exit 1 with the reason
    r.control.download_error = "disk full";
    EXPECT(r.run({"models", "get", bolt, "--yes"}) == kExitFailed && has(r.err.str(), "disk full"));
    r.control.download_error.clear(), r.control.calls.clear();
    // Installed, unknown and coming models fetch nothing
    EXPECT(r.run({"models", "get", "coder-iq1_m"}) == kExitOk && has(r.out.str(), "installed already"));
    EXPECT(r.run({"models", "get", "gpt-9", "--yes"}) == kExitUsage);
    EXPECT(r.run({"models", "get", "qwen3.8 27b", "--yes"}) == kExitUsage);
    EXPECT(r.run({"models", "get"}) == kExitUsage && r.control.calls.empty());
}

// A download that does not fit is refused before the first byte, with the numbers; the spare stays free
void test_space_error() {
    constexpr uint64_t gb = 1'000'000'000ULL;
    EXPECT(space_error("bolt", 40 * gb, 100 * gb).empty());
    EXPECT(space_error("bolt", 0, 0).empty());              // nothing to fetch
    EXPECT(space_error("bolt", 40 * gb, 45 * gb).empty());  // exactly the spare stays
    const std::string e = space_error("bolt", 40 * gb, 44 * gb);
    EXPECT(has(e, "not enough free space for bolt") && has(e, "40.0 GB needed") && has(e, "44.0 GB free") &&
           has(e, "5.0 GB must stay free"));
    EXPECT(!space_error("bolt", 40 * gb, 10 * gb).empty());
}

std::vector<nlohmann::json> events(const std::string& text) {
    std::vector<nlohmann::json> out;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) out.push_back(nlohmann::json::parse(line));
    return out;
}

void test_models_get_json() {
    Rig r("cmd-models-get-json");
    licence_on_bolt(r);
    const std::string bolt = "nemotron-bolt-74b-a9b-24gb";
    // Without --yes a program gets the licence and "needs_confirm"; it asks its user and calls again with --yes
    EXPECT(r.run({"models", "get", bolt, "--json"}) == kExitNeedsConfirm && r.control.calls.empty());
    auto ev = events(r.out.str());
    EXPECT(ev.size() == 2 && ev[0]["event"] == "licence" && ev[1]["event"] == "needs_confirm");
    EXPECT(ev[0]["licence"]["name"] == "NVIDIA Open Model License" && ev[0]["size_gb"] == 41);
    EXPECT(r.run({"models", "get", bolt, "--json", "--yes"}) == kExitOk);
    ev = events(r.out.str());
    EXPECT(ev.size() == 3 && ev[1]["event"] == "progress" && ev[1]["line"] == "fetching " + bolt + " 50 %");
    EXPECT(ev[2]["event"] == "done" && ev[2]["id"] == bolt);
    r.control.download_error = "no network";
    EXPECT(r.run({"models", "get", bolt, "--json", "--yes"}) == kExitFailed);
    ev = events(r.out.str());
    EXPECT(ev.back()["event"] == "error" && ev.back()["message"] == "no network");
    EXPECT(r.run({"models", "get", "coder-iq1_m", "--json"}) == kExitOk);
    EXPECT(events(r.out.str())[0]["already_installed"] == true);
}

// Ctrl+C during a download ends it with one line that names the resume, and the process lives on to say it
void test_models_get_ctrl_c_keeps_the_partial_file() {
    Rig r("cmd-models-get-ctrl-c");
    licence_on_bolt(r);
    const std::string bolt = "nemotron-bolt-74b-a9b-24gb";
    r.control.download_error = "cancelled";
    r.control.signal_during_download = SIGINT;
    EXPECT(r.run({"models", "get", bolt, "--yes"}) == kExitFailed);
    EXPECT(r.err.str().contains("Stopped. The part already downloaded stays; run the same command to continue."));
    EXPECT(!r.err.str().contains("tona models get: cancelled"));
    EXPECT(r.run({"models", "get", bolt, "--json", "--yes"}) == kExitFailed);
    EXPECT(events(r.out.str()).back()["event"] == "stopped");
    r.control.signal_during_download = 0;  // the next run starts clean and is not "stopped" by the old request
    r.control.download_error = "no network";
    EXPECT(r.run({"models", "get", bolt, "--yes"}) == kExitFailed);
    EXPECT(r.err.str().contains("tona models get: no network"));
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
        test_coming_tasks();
        test_use();
        test_use_reports_the_start();
        test_config_keeps_other_lines();
        test_config_agents_and_context();
        test_config_mac_limits();
        test_licence_command();
        test_accept_command();
        test_policy_commands();
        test_models_get();
        test_models_get_json();
        test_models_get_ctrl_c_keeps_the_partial_file();
        test_space_error();
        test_doctor_and_dispatch();
        test_doctor_checks_pure();
    });
}
