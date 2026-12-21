// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The text of the last page: which models the server has, and the commands that work after this install.
#include <algorithm>
#include <format>

#include "core/catalog.h"
#include "core/sys.h"
#include "offer/offer.h"
#include "tui.h"
#include "tui_widgets.h"

namespace tona::install {

namespace {

// The agents `tona <agent>` starts (engine/client/agents/agent.cpp): program name and product name
struct AgentName {
    const char* program;
    const char* product;
};

const AgentName kAgents[] = {{"claude", "Claude Code"}, {"opencode", "OpenCode"}, {"junie", "Junie"}, {"pi", "Pi"}};

std::string name_of(const std::string& id) {
    const offer::ModelCard* c = offer::model_card(id);
    return c ? c->name : id;
}

std::string joined(const std::vector<std::string>& names) {
    std::string out;
    for (const std::string& n : names) out += (out.empty() ? "" : ", ") + n;
    return out;
}

}  // namespace

std::vector<std::string> installed_agents() {
    std::vector<std::string> out;
    for (const AgentName& a : kAgents)
        if (which(a.program)) out.emplace_back(a.program);
    return out;
}

// Agents are for code: a knowledge or audio install has no use for the block about them
bool has_coding_model(const Settings& s) {
    const std::vector<std::string> chosen = models_of(s);
    return !s.languages.empty() || std::any_of(chosen.begin(), chosen.end(), [](const std::string& id) {
        const offer::ModelCard* c = offer::model_card(id);
        return c && std::find(c->tasks.begin(), c->tasks.end(), "coding") != c->tasks.end();
    });
}

std::string tona_program(const Target& t) {
    return t.release ? native_path(t.root + "/current/bin/" + exe_name("tona"))
                     : native_path(t.repo + "/work/build/engine/" + exe_name("tona"));
}

ReadyModels ready_models(const Settings& s) {
    ReadyModels r;
    for (const std::string& id : models_of(s)) {
        if (is_audio_model(id))
            r.audio.push_back(name_of(id));
        else if (id == s.model)
            r.chat = name_of(id);
        else
            r.also.push_back(name_of(id));
    }
    return r;
}

std::string ready_headline_text(const ReadyModels& m, const std::string& base_url, bool server_up) {
    if (m.chat.empty())
        return server_up ? std::format("Server {} · Audio to text only", base_url)
                         : std::string("Audio to text only · server not started yet");
    return server_up ? std::format("Server {} · Model {}", base_url, m.chat)
                     : std::format("Model {} · server not started yet", m.chat);
}

std::vector<std::string> ready_model_rows(const ReadyModels& m) {
    if (m.chat.empty()) return m.audio.empty() ? std::vector<std::string>{} : std::vector{"Models: " + joined(m.audio)};
    // One line: the other chat models first, then the audio models; the mark says which chat model starts the server
    std::vector<std::string> names = m.also;
    names.insert(names.end(), m.audio.begin(), m.audio.end());
    if (names.empty()) return {};
    return {(m.also.empty() ? "" : m.chat + " starts with the server. ") + "Also downloaded: " + joined(names)};
}

std::vector<std::string> what_next_lines(const std::vector<std::string>& path_hint,
                                         const std::vector<std::string>& installed, const NextInfo& info) {
    std::vector<std::string> out = path_hint;
    // The PATH note comes first: the commands below work only once it is done. No blank row between them: the page has
    // 24 rows and a long hint with four agents fills them.
    const auto row = [&](const std::string& cmd, const std::string& what) {
        out.emplace_back(ui::pad(cmd, kCommandWidth) + what);
    };
    if (!info.tona_command) {
        out.emplace_back("Command tona is off: run the program by its path.");
        out.emplace_back(info.tona_path + (info.server_up ? " status" : " start"));
        return out;
    }
    // Without "Start at login" nothing has started the server: say how, before anything that needs it
    if (!info.server_up) row("tona start", "start the server (agents start it themselves)");
    if (info.has_app) row("tona app", "open the local chat and notes app");
    row("tona", "open the control center");
    row("tona status", "see the state, also over SSH");
    row("tona api", "OpenAI & Anthropic endpoints + API key");
    if (!info.coding_agents) return out;
    out.emplace_back(kAgentsTitle);
    // One row per agent that is there; the others share one line, so the page fits 24 rows with a path hint above it
    std::string missing;
    for (const AgentName& a : kAgents) {
        if (std::find(installed.begin(), installed.end(), a.program) != installed.end())
            row(std::string("tona ") + a.program + " ~/project", a.product);
        else
            missing += (missing.empty() ? "" : ", ") + std::string(a.product);
    }
    if (installed.empty()) {
        out.emplace_back("No coding agent found (" + missing + "). Install one first:");
        out.emplace_back(ui::docs_link("docs/use/client.md#coding-agents"));
    } else if (!missing.empty()) {
        out.emplace_back(std::string(kNotInstalled) + missing);
    }
    return out;
}

}  // namespace tona::install
