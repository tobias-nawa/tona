// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The coding agents `tona claude|opencode|junie|pi` start against the server. One module per agent (agent_claude.cpp
// and the others) turns a context (port, context size, key, model, project) into the command to run: program,
// arguments and the environment of this one invocation. The modules never start a process, so each is tested without
// any. The shared part (server, folder, wait, start, exit question) is agent_launch.h.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/net.h"

namespace tona::client {

// What the environment variables and the settings file say (docs/use/environment.md, "the tona command")
struct AgentSettings {
    std::string tools;                 // TONA_TOOLS: "" all tools, "lean", or a list of Claude Code tools
    std::string compact = "128k";      // TONA_COMPACT
    std::string mode = "acceptEdits";  // TONA_MODE
    std::string effort = "medium";     // TONA_EFFORT, else TONA_EFFORT of tona.conf
    std::string pi_dir;                // PI_CODING_AGENT_DIR, else ~/.pi/agent
};

struct AgentModel {
    std::string id;
    std::string name;
    int64_t n_ctx = 0;
    bool reasoning = true;
    bool vision = false;
    bool active = false;
    bool loaded = false;
};

struct AgentContext {
    int port = tona::kDefaultPort;
    bool vision = false;  // the server reads images (/v1/models): the agent may attach them
    int64_t n_ctx = 0;    // context size of the server (/health); 0 when it did not say
    std::string key = "local";
    // Neutral fallback when the server does not name its model (/v1/models)
    std::string model_id = "local-model";
    std::string model_name = "Local model (tona)";
    std::vector<AgentModel> models;  // all installed/registered models from /v1/models (empty -> single model_id)
    std::string project;             // folder name of the working directory, sent as X-Tona-Project
    std::string project_key;         // key of the project (git root), sent as X-Tona-Project-Key; empty: none
    std::string project_path;        // its path, percent-encoded, sent as X-Tona-Project-Path
    bool project_memory = false;     // the project memory is on for it, so the hint names the marker
    std::string hint_file;           // the note every agent gets in its instructions (write_hint)
    std::string hint_text;           // the same text
    std::string state_dir;           // junie-models/ lives here
    AgentSettings settings;
};

struct AgentCommand {
    std::string program;
    std::vector<std::string> args;
    std::vector<std::pair<std::string, std::string>> env;  // set for this agent only
};

// Each fills `out` and returns an error text, empty on success. `user_args` are the agent's own arguments as the user
// typed them (after the project folder); they come last, so they win.
std::string claude_command(const AgentContext& c, const std::vector<std::string>& user_args, AgentCommand& out);
std::string opencode_command(const AgentContext& c, const std::vector<std::string>& user_args, AgentCommand& out);
std::string junie_command(const AgentContext& c, const std::vector<std::string>& user_args, AgentCommand& out);
std::string pi_command(const AgentContext& c, const std::vector<std::string>& user_args, AgentCommand& out);

// "claude", "opencode", "junie" or "pi"
std::span<const char* const> agent_names();
bool is_agent(const std::string& word);

// Where the supported agents and their installation are described
inline constexpr const char* kAgentDocs =
    "https://github.com/tobias-nawa/tona/blob/main/docs/use/client.md#coding-agents";

// The text of `tona <agent> --help`
std::string agent_usage(const std::string& agent);
// The command of the agent called `agent` (error text for an unknown name)
std::string agent_command(const std::string& agent, const AgentContext& c, const std::vector<std::string>& user_args,
                          AgentCommand& out);

// The note in the instructions: never stop the server or take its port. An agent once took the server for a leftover
// process of its own app and killed it (2026-11-03).
// `memory`: the project memory is on, so one more sentence names the marker for clean subagents
std::string hint_text(int port, bool memory = false);

// True for chat/coding LLM model ids; excludes audio, OCR, embedding, mmproj, and drafter side models.
bool is_chat_model_id(std::string_view id);

// Deduplicates chat models in `c.models` (active model first) and merges any installed chat models from
// `<state_dir>/models-catalog.json` or `<models_dir>`.
void merge_catalog_chat_models(const std::string& state_dir, const std::string& models_dir, AgentContext& c);

// True if an argument of the user starts with `prefix` ("--effort" also covers "--effort=high")
bool has_arg_with_prefix(const std::vector<std::string>& args, const std::string& prefix);

// Replaces `path` with `content` atomically (written next to it first); creates the directory. Error text or "".
std::string write_file_atomic(const std::string& path, const std::string& content);

}  // namespace tona::client
