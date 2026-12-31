// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona use, tona config, tona doctor and the real services
#include <algorithm>
#include <cctype>
#include <chrono>
#include <iostream>
#include <ostream>

#include "client/commands/commands.h"
#include "client/commands/commands_internal.h"
#include "client/commands/doctor_probe.h"
#include "client/commands/help.h"
#include "client/commands/service_cmd.h"
#include "client/server_log.h"
#include "client/views/format.h"
#include "client/views/text.h"
#include "client/views/ui.h"
#include "core/catalog.h"
#include "core/flow.h"
#include "core/service/port.h"

namespace tona::client {

using nlohmann::json;

namespace {

bool take_flag(std::vector<std::string>& args, const std::string& flag) {
    const auto it = std::find(args.begin(), args.end(), flag);
    if (it == args.end()) return false;
    args.erase(it);
    return true;
}

// Conversations that a restart cuts, as one line each
std::string conversation_list(const ServerView& v) {
    std::string out;
    for (const Conversation& c : v.running)
        if (c.state != "waiting")
            out += "  " + (c.agent.empty() ? "–" : c.agent) + "  " + project_label(c.project) + "\n";
    return out;
}

// True when the restart may go on: nothing runs, --yes, or the user said yes
bool may_restart(const ServerView& v, bool yes, Io& io) {
    if (v.conversation_count() == 0 || yes) return true;
    const std::string question = fill(tr("use_cuts"), fnum(v.conversation_count())) + "\n" + conversation_list(v);
    if (!io.ask) {
        *io.err << question << tr("use_need_yes") << "\n";
        return false;
    }
    return io.ask(question + tr("use_ask"));
}

// Attempts live in-process switch via POST /admin/switch when only the model changed (not ctx or agents).
// Returns -1 when a full restart fallback is needed, otherwise an ExitCode.
int try_live_use(const Env& env, Services& svc, const std::string& id, Io& io) {
    const install::Settings before = load_settings(env);
    install::Settings after;
    if (const std::string err = plan_switch_settings(env, svc.catalog(), id, after); !err.empty())
        return *io.err << "tona use: " << err << "\n", kExitFailed;
    if (after.ctx != before.ctx || after.seqs != before.seqs) return -1;
    const LiveSwitchResult sw = svc.live_switch(id);
    if (sw.status == LiveSwitchStatus::Unsupported) return -1;
    if (sw.status == LiveSwitchStatus::Failed) return *io.err << "tona use: " << sw.error << "\n", kExitFailed;
    if (const std::string err = save_settings(env, after); !err.empty())
        return *io.err << "tona use: " << err << "\n", kExitFailed;
    *io.out << fill(tr("use_done_live"), model_label(svc.offer(), id)) << "\n";
    return kExitOk;
}

// tona use cannot load a side model: it names the command that reads with it
std::string side_model_refusal(const std::string& id) {
    const bool audio = install::is_audio_model(id);
    return "tona use: " + id + " is " + (audio ? "an audio" : "a document") + " model; " +
           (audio ? "audio models are used via tona transcribe" : "the document reader is used via tona ocr") +
           ", not tona use";
}

}  // namespace

int run_use(std::vector<std::string> args, const Env& env, Services& svc, Io& io) {
    const bool yes = take_flag(args, "--yes"), no_restart = take_flag(args, "--no-restart");
    if (args.size() != 1) return usage_error(*io.err, "use", "expected one model");
    const std::string id = install::resolve_model(args[0]);
    if (id.empty()) return *io.err << fill(tr("use_unknown"), args[0]) << "\n", kExitUsage;
    if (install::is_side_model(id)) {
        *io.err << side_model_refusal(id) << "\n";
        return kExitUsage;
    }
    const ServerView v = svc.status();
    const bool restart = v.up && !no_restart;
    if (restart && svc.live_switch) {
        if (const int rc = try_live_use(env, svc, id, io); rc >= 0) return rc;
    }
    if (restart && !may_restart(v, yes, io)) return *io.err << tr("use_cancelled") << "\n", kExitNeedsConfirm;
    const std::string err =
        restart ? switch_model(env, *svc.control, svc.catalog(), id) : prepare_switch(env, svc.catalog(), id);
    if (!err.empty()) return *io.err << "tona use: " << err << "\n", kExitFailed;
    *io.out << fill(tr(restart ? "use_done_restart" : "use_done_saved"), model_label(svc.offer(), id)) << "\n";
    // The restart is not done when the command returns: say whether the server came up, as `tona start` does
    if (restart && report_server_start(env, *io.out) != 0) return kExitFailed;
    return kExitOk;
}

namespace {

// Agents and context change what the server starts with: setting them restarts it, as `tona use` does
bool restarts_server(const std::string& key) { return key == "agents" || key == "context"; }

// A new port does not move a server that runs: it keeps its port until the restart. Say so, and note the port so that
// `tona status` and `tona doctor` still find that server.
void note_running_port(const Env& env, int new_port, Io& io) {
    const int running = following_running_server(env).port;
    if (running == new_port || install::probe_port(running) != install::PortState::Ours) return;
    remember_running_port(env, running);
    *io.out << fill(tr("config_port_kept"), std::to_string(running)) << "\n";
}

int set_config(std::vector<std::string> args, const Env& env, Services& svc, Io& io) {
    const bool yes = take_flag(args, "--yes"), no_restart = take_flag(args, "--no-restart");
    if (args.size() != 3) return usage_error(*io.err, "config", "expected: set <key> <value>");
    if (args[1] == "model") return *io.err << "tona config: model is read-only, use: tona use <model>\n", kExitUsage;
    Config c = load_config(env);
    if (svc.resolve) c.resolve = svc.resolve;
    if (const std::string err = set_value(c, args[1], args[2]); !err.empty())
        return *io.err << "tona config: " << err << "\n", kExitUsage;
    const bool asked = restarts_server(args[1]) && !no_restart;
    const ServerView v = asked ? svc.status() : ServerView{};
    if (v.up && !may_restart(v, yes, io)) return *io.err << tr("use_cancelled") << "\n", kExitNeedsConfirm;
    if (const std::string err = save_config(env, c); !err.empty())
        return *io.err << "tona config: " << err << "\n", kExitFailed;
    if (!v.up) {
        *io.out << args[1] << "=" << get_value(c, args[1]) << "  ("
                << tr(asked ? "config_applies_next_start" : "config_applies") << ")\n";
        if (args[1] == "port") note_running_port(env, c.s.port, io);
        return kExitOk;
    }
    if (const std::string err = svc.control->restart(); !err.empty())
        return *io.err << "tona config: " << err << "\n", kExitFailed;
    *io.out << fill(tr("config_done_restart"), args[1], get_value(c, args[1])) << "\n";
    return report_server_start(env, *io.out) != 0 ? kExitFailed : kExitOk;
}

}  // namespace

int run_config(std::vector<std::string> args, const Env& env, Services& svc, Io& io) {
    if (!args.empty() && args[0] == "set") return set_config(std::move(args), env, svc, io);
    Config c = load_config(env);
    if (args.size() == 1 && args[0] == "list") {
        for (const SettingSpec& spec : setting_specs()) *io.out << spec.key << "=" << get_value(c, spec.key) << "\n";
        return kExitOk;
    }
    // The model is no setting that `config set` changes (tona use does); it is readable as the name with its id
    if (args.size() == 2 && args[0] == "get" && args[1] == "model")
        return *io.out << model_label(svc.offer(), get_value(c, "model")) << "\n", kExitOk;
    if (args.size() == 2 && args[0] == "get") {
        if (!find_setting(args[1])) return *io.err << "tona config: unknown key '" << args[1] << "'\n", kExitUsage;
        return *io.out << get_value(c, args[1]) << "\n", kExitOk;
    }
    return usage_error(*io.err, "config",
                       args.empty() ? "expected list, get or set" : "unknown form '" + args[0] + "'");
}

int run_doctor(std::vector<std::string> args, const Env& env, Services& svc, Io& io) {
    const bool as_json = take_flag(args, "--json");
    const bool answers = take_flag(args, "--answers");
    if (!args.empty()) return usage_error(*io.err, "doctor", "unexpected argument '" + args[0] + "'");
    // --answers asks the loaded model instead of looking at the machine: a server that runs is the precondition
    const std::vector<Check> checks = answers && svc.answers ? svc.answers() : svc.doctor(load_settings(env));
    json out = json::array();
    bool warn = false;
    for (const Check& c : checks) {
        warn |= !c.ok;
        out.push_back({{"check", c.name}, {"ok", c.ok}, {"detail", c.detail}, {"fix", c.fix}});
        if (!as_json)
            *io.out << (c.ok ? "ok    " : "warn  ") << c.name << "  " << c.detail << (c.ok ? "" : "  -> " + c.fix)
                    << "\n";
    }
    if (as_json) *io.out << out.dump(2) << "\n";
    return warn ? kExitWarnings : kExitOk;
}

namespace {

std::string mask_api_key(const std::string& key) {
    if (key.empty()) return {};
    if (key.size() <= 8) return "****";
    return key.substr(0, 4) + "..." + key.substr(key.size() - 4);
}

std::string format_api_key_line(bool enabled, const std::string& raw_key, bool show_key) {
    if (!enabled) return "off";
    if (raw_key.empty()) return "(not created yet - run 'tona setup')";
    if (show_key) return raw_key;
    return mask_api_key(raw_key) + " (run 'tona api --show-key' to reveal)";
}

}  // namespace

int run_api(std::vector<std::string> args, const Env& env, Services& svc, Io& io) {
    const bool as_json = take_flag(args, "--json");
    const bool show_key = take_flag(args, "--show-key");
    if (!args.empty()) return usage_error(*io.err, "api", "unexpected argument '" + args[0] + "'");
    const install::Settings s = load_settings(env);
    // The server of before a saved port change keeps its port until the restart: its address is the one that answers
    const Env running = following_running_server(env);
    const std::string base = running.url();
    const std::string openai = base + "/v1";
    const Offer offer = svc.offer();
    const std::string model = s.model.empty() ? "default" : s.model;
    const std::string model_shown = model_label(offer, model);
    const ModelCard* card = offer.find(model);
    const std::string key_file = resolve_local_api_key_file(env);
    const bool api_key_enabled = !key_file.empty();
    const std::string raw_key = api_key_enabled ? load_local_api_key(env) : std::string{};
    const std::string shown_key =
        (!api_key_enabled || raw_key.empty()) ? std::string{} : (show_key ? raw_key : mask_api_key(raw_key));
    if (as_json) {
        const json j = {{"openai_endpoint", openai},
                        {"anthropic_endpoint", base},
                        {"model", model},
                        {"model_name", card ? card->name : std::string()},
                        {"api_key_enabled", api_key_enabled},
                        {"api_key_file", key_file},
                        {"api_key", shown_key}};
        *io.out << j.dump(2) << "\n";
        return kExitOk;
    }
    *io.out << "OpenAI endpoint:    " << openai << "\n"
            << "Anthropic endpoint: " << base << "\n";
    if (running.port != env.port) *io.out << fill(tr("cmd_port_saved"), std::to_string(env.port)) << "\n";
    *io.out << "Model:              " << model_shown << "\n"
            << (api_key_enabled ? "API key file:       " + key_file + "\n" : std::string())
            << "API key:            " << format_api_key_line(api_key_enabled, raw_key, show_key) << "\n"
            << "\n"
            << "Coding agents (run inside your project folder): tona claude | tona opencode | tona junie | tona pi\n";
    return kExitOk;
}

Services system_services(const Env& env, Control& control) {
    Services svc;
    svc.control = &control;
    // A server that accepts and does not answer (busy, loading) is waited for and then called busy, never "not running"
    svc.status = [env] {
        return fetch_server_view_waiting(following_running_server(env).url(), load_local_api_key(env), kStatusBusyWaitS,
                                         kBusyWindowS, [](const std::string& line) { std::cerr << line << "\n"; });
    };
    svc.catalog = [env] { return installed_catalog(env); };
    svc.offer = [] { return build_offer(); };
    svc.budget = [env] { return install::budget_of(install::detect(env.target().dir())); };
    svc.start_error = [env] { return last_start_error(env); };
    svc.doctor = [env](const install::Settings& s) { return run_checks(gather_facts(env, s)); };
    svc.answers = [env] {
        constexpr double kLimitS = 60;  // the longest an answer of this size may take on any supported machine
        const auto t0 = std::chrono::steady_clock::now();
        const auto seconds = [t0] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        return run_answer_checks(http_chat_call(following_running_server(env).url(), load_local_api_key(env), kLimitS),
                                 seconds, kLimitS);
    };
    svc.live_switch = [env](const std::string& id) { return live_switch_model(env, id); };
    return svc;
}

}  // namespace tona::client
