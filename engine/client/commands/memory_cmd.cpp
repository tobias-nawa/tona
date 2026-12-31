// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona memory [list|on|off|add|delete|sure|adopt] (#1642): the project memory of the folder you are in. It is the
// same API as the app page (/tona/v1/memory/*), so everything here works without the app. `--json` prints the
// server's answer.
#include <algorithm>
#include <filesystem>
#include <ostream>
#include <string>
#include <vector>

#include "base/project_key.h"
#include "client/commands/commands_internal.h"
#include "client/commands/help.h"
#include "client/env.h"
#include "client/memory_api.h"

namespace tona::client {

namespace {

using nlohmann::json;
namespace fs = std::filesystem;

constexpr const char* kAppCommand = "tona app";  // the app page "Project memory" is in its menu

bool take_flag(std::vector<std::string>& args, const std::string& flag) {
    const auto it = std::find(args.begin(), args.end(), flag);
    if (it == args.end()) return false;
    args.erase(it);
    return true;
}

std::string joined(const std::vector<std::string>& args, size_t from) {
    std::string out;
    for (size_t i = from; i < args.size(); i++) out += (out.empty() ? "" : " ") + args[i];
    return out;
}

struct Ctx {
    const Env& env;
    Io& io;
    std::string key;  // the project of the current folder
    std::string name, path;
    std::string api_key;
    bool as_json = false;
};

// The one line every answer ends with
void footer(const Ctx& c) {
    if (!c.as_json) *c.io.out << "Open it in the app: " << kAppCommand << "\n";
}

bool ok(const MemoryAnswer& a) { return a.reached && a.status >= 200 && a.status < 300; }

MemoryAnswer call(const Ctx& c, const std::string& method, const std::string& suffix, const json& body = json()) {
    return memory_call(c.env.port, c.api_key, method, "/tona/v1/memory/" + suffix, body);
}

// Prints why a call failed; returns the exit code
int failed(const Ctx& c, const MemoryAnswer& a) {
    if (!a.reached) return *c.io.err << "tona: the server does not answer (tona status)\n", kExitServerDown;
    std::string why = text_field(a.body, "reason");
    if (why.empty()) why = text_field(a.body, "error");
    *c.io.err << "tona: refused (HTTP " << a.status << (why.empty() ? "" : ", " + why) << ")\n";
    return kExitFailed;
}

// Project memory runs through Lookback: say so when Lookback is off (the answers of the engine carry the field)
void lookback_note(const Ctx& c, const json& body) {
    if (body.is_object() && body.contains("lookback_enabled") && body["lookback_enabled"] == false)
        *c.io.out << "Lookback is off, so project memory does nothing (set TONA_LOOKBACK=on and restart the server).\n";
}

int cmd_list(const Ctx& c) {
    const MemoryAnswer a = call(c, "GET", c.key);
    if (!ok(a)) return failed(c, a);
    if (c.as_json) return *c.io.out << a.body.dump(2) << "\n", kExitOk;
    const json& p = a.body;
    *c.io.out << text_field(p, "name") << "  " << text_field(p, "path") << "\n"
              << "memory: " << (flag_field(p, "enabled") ? "on" : "off") << "\n";
    lookback_note(c, p);
    for (const json& e : array_field(p, "entries")) {
        if (text_field(e, "status") != "active") continue;
        *c.io.out << text_field(e, "id") << "\t" << text_field(e, "kind") << "\t" << text_field(e, "strength") << "\t"
                  << text_field(e, "date") << "\t" << text_field(e, "text") << "\n";
    }
    footer(c);
    return kExitOk;
}

int cmd_enable(const Ctx& c, bool enabled, bool all) {
    // The folder's name and path go with the switch, so the app lists the project by its folder
    const MemoryAnswer a = all ? call(c, "PUT", "default", {{"enabled", enabled}})
                               : call(c, "PUT", c.key, {{"enabled", enabled}, {"name", c.name}, {"path", c.path}});
    if (!ok(a)) return failed(c, a);
    if (c.as_json) return *c.io.out << a.body.dump(2) << "\n", kExitOk;
    *c.io.out << "project memory " << (enabled ? "on" : "off")
              << (all ? " for every project\n" : " for this project\n");
    lookback_note(c, a.body);
    footer(c);
    return kExitOk;
}

int cmd_add(const Ctx& c, const std::vector<std::string>& args) {
    if (args.size() < 3) return usage_error(*c.io.err, "memory", "add rule|decision|fact|dead_end <text>");
    const MemoryAnswer a = call(c, "POST", c.key + "/entries", {{"kind", args[1]}, {"text", joined(args, 2)}});
    if (!ok(a)) return failed(c, a);
    if (c.as_json) return *c.io.out << a.body.dump(2) << "\n", kExitOk;
    *c.io.out << "saved as " << text_field(a.body, "id") << "\n";
    footer(c);
    return kExitOk;
}

int cmd_entry(const Ctx& c, const std::string& method, const std::string& id, const json& body, const char* done) {
    const MemoryAnswer a = call(c, method, c.key + "/entries/" + id, body);
    if (!ok(a)) return failed(c, a);
    if (c.as_json) return *c.io.out << a.body.dump(2) << "\n", kExitOk;
    *c.io.out << done << " " << id << "\n";
    footer(c);
    return kExitOk;
}

int cmd_delete(const Ctx& c, std::vector<std::string>& args) {
    if (take_flag(args, "--project")) {
        const MemoryAnswer a = call(c, "DELETE", c.key);
        if (!ok(a)) return failed(c, a);
        if (!c.as_json) *c.io.out << "removed the memory of this project\n";
        footer(c);
        return kExitOk;
    }
    if (args.size() != 2) return usage_error(*c.io.err, "memory", "delete <id> | delete --project");
    return cmd_entry(c, "DELETE", args[1], json(), "deleted");
}

// The folder a project had before it moved: its key, by the same rule the launcher uses
int cmd_adopt(const Ctx& c, const std::vector<std::string>& args) {
    if (args.size() != 2) return usage_error(*c.io.err, "memory", "adopt <old folder>");
    const std::string from = base::project_identity(fs::path(args[1])).key;
    const MemoryAnswer a = call(c, "POST", c.key + "/adopt", {{"from", from}});
    if (!ok(a)) return failed(c, a);
    if (!c.as_json) *c.io.out << "took over the entries of " << args[1] << "\n";
    footer(c);
    return kExitOk;
}

}  // namespace

int run_memory(std::vector<std::string> args, const Env& env, Io& io) {
    Ctx c{env, io, {}, {}, {}, load_local_api_key(env), false};
    c.as_json = take_flag(args, "--json");
    const bool all = take_flag(args, "--all");
    std::error_code ec;
    const base::ProjectId id = base::project_identity(fs::current_path(ec));
    c.key = id.key, c.name = id.name, c.path = id.path;
    const std::string word = args.empty() ? "list" : args[0];
    if (all && word != "on" && word != "off") return usage_error(*io.err, "memory", "--all goes with on and off");
    if (word == "list") return cmd_list(c);
    if (word == "on" || word == "off") {
        return cmd_enable(c, word == "on", all);
    }
    if (word == "add") return cmd_add(c, args);
    if (word == "delete") return cmd_delete(c, args);
    if (word == "sure" && args.size() == 2)
        return cmd_entry(c, "PATCH", args[1], {{"strength", "sure"}}, "kept as sure:");
    if (word == "adopt") return cmd_adopt(c, args);
    return usage_error(*io.err, "memory", "unknown action '" + word + "' (list, on, off, add, delete, sure, adopt)");
}

}  // namespace tona::client
