// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What each agent module makes of a context: program, arguments, environment and the files it writes. No process, no
// server (the launcher with a fake agent is test_agent_launch.cpp).
#include <algorithm>
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "client/agents/agent.h"
#include "client/agents/agent_launch.h"
#include "client/env.h"
#include "client/tests/client_testkit.h"
#include "core/sys.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {

AgentContext context(const std::string& dir) {
    AgentContext c;
    c.port = 8676, c.n_ctx = 262144, c.key = "secretkey", c.project = "shop";
    c.hint_text = hint_text(c.port), c.hint_file = dir + "/agent-hint.md", c.state_dir = dir;
    c.settings.pi_dir = dir + "/pi";
    return c;
}

std::string env_of(const AgentCommand& cmd, const std::string& name) {
    for (const auto& [k, v] : cmd.env)
        if (k == name) return v;
    return "<unset>";
}

bool has_arg(const AgentCommand& cmd, const std::string& a) {
    return std::find(cmd.args.begin(), cmd.args.end(), a) != cmd.args.end();
}

// Project memory (#1642): every agent sends the key and the path of the project next to its name; the hint names the
// marker only when the memory is on for the project
void test_project_memory_headers_and_hint() {
    TempDir dir("agent-memory");
    AgentContext c = context(dir.path().string());
    c.project_key = "00000000000000a1", c.project_path = "%2Fhome%2Fme%2Fshop";
    AgentCommand cmd;
    EXPECT(claude_command(c, {}, cmd).empty());
    EXPECT(env_of(cmd, "ANTHROPIC_CUSTOM_HEADERS") ==
           "X-Tona-Project: shop\nX-Tona-Project-Key: 00000000000000a1\nX-Tona-Project-Path: %2Fhome%2Fme%2Fshop\n"
           "X-Tona-Compact: 128000");
    AgentCommand pi;
    EXPECT(pi_command(c, {}, pi).empty());
    EXPECT(env_of(pi, "TONA_PROJECT_KEY") == "00000000000000a1" &&
           env_of(pi, "TONA_PROJECT_PATH") == "%2Fhome%2Fme%2Fshop");
    AgentCommand oc;
    EXPECT(opencode_command(c, {}, oc).empty());
    EXPECT(env_of(oc, "TONA_PROJECT_KEY") == "00000000000000a1");
    AgentCommand ju;
    EXPECT(junie_command(c, {}, ju).empty());
    EXPECT(env_of(ju, "TONA_PROJECT_KEY") == "00000000000000a1");
    EXPECT(!hint_text(8676).contains("tona:no-memory"));  // off: the prompt is what it was
    EXPECT(hint_text(8676, true).contains("[tona:no-memory]") && hint_text(8676, true).starts_with(hint_text(8676)));
}

void test_claude_settings_and_order() {
    TempDir dir("agent-claude");
    AgentContext c = context(dir.path().string());
    AgentCommand cmd;
    EXPECT(claude_command(c, {"-p", "hi there"}, cmd).empty());
    EXPECT(cmd.program == "claude");
    EXPECT(env_of(cmd, "ANTHROPIC_BASE_URL") == "http://127.0.0.1:8676");
    EXPECT(env_of(cmd, "ANTHROPIC_AUTH_TOKEN") == "secretkey");
    EXPECT(env_of(cmd, "ANTHROPIC_MODEL") == "local-model");
    EXPECT(env_of(cmd, "ANTHROPIC_DEFAULT_HAIKU_MODEL") == "local-model");
    EXPECT(env_of(cmd, "ANTHROPIC_DEFAULT_SONNET_MODEL") == "local-model");
    EXPECT(env_of(cmd, "ANTHROPIC_DEFAULT_OPUS_MODEL") == "local-model");
    EXPECT(env_of(cmd, "ANTHROPIC_CUSTOM_MODEL_OPTION") == "local-model");
    EXPECT(env_of(cmd, "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME") == c.model_name);
    EXPECT(env_of(cmd, "ANTHROPIC_CUSTOM_HEADERS") == "X-Tona-Project: shop\nX-Tona-Compact: 128000");
    EXPECT(env_of(cmd, "CLAUDE_CODE_MAX_CONTEXT_TOKENS") == "262144");
    EXPECT(env_of(cmd, "CLAUDE_CODE_AUTO_COMPACT_WINDOW") == "128k");
    const std::string settings_file = dir.path().string() + "/claude-settings.json";
    const std::vector<std::string> head = {"--permission-mode", "acceptEdits", "--append-system-prompt",
                                           c.hint_text,         "--settings",  settings_file,
                                           "--effort",          "medium",      "-p",
                                           "hi there"};
    EXPECT(cmd.args == head);  // the user's own arguments come last and arrive unsplit
    const json claude_cfg = json::parse(read_text(settings_file));
    EXPECT(claude_cfg["availableModels"] == json::array({"local-model"}));

    c.n_ctx = 65536;  // below 128K compacting at 128k would never happen
    c.model_name.clear();
    AgentCommand tiny;
    EXPECT(claude_command(c, {}, tiny).empty() && env_of(tiny, "CLAUDE_CODE_AUTO_COMPACT_WINDOW") == "<unset>" &&
           env_of(tiny, "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME") == "<unset>");
}

void test_claude_multi_model_settings() {
    TempDir dir("agent-claude-models");
    AgentContext c = context(dir.path().string());
    c.model_id = "ornith-1.5-35b-a3b";
    c.model_name = "Ornith 1.5";
    c.models = {
        {"coder-iq1_m", "Qwen3.8 Coder", 262144, true, true, false, false},
        {"ornith-1.5-35b-a3b", "Ornith 1.5", 131072, true, false, true, true},
        {"qwen4-35b-a3b", "Qwen4 35B", 131072, true, false, false, false},
        {"qwen4-35b-a3b", "Duplicate", 131072, true, false, false, false},
        {"cohere-transcribe-2.0", "Audio", 0, false, false, false, false},
        {"mineru-2.5-pro", "OCR", 0, false, false, false, false},
        {"coder-iq1_m-mmproj", "MMProj", 0, false, false, false, false},
        {"mtp-qwen4-35b-a3b-q8_0", "Drafter", 0, false, false, false, false},
        {"qwen3-embedding", "Embed", 0, false, false, false, false},
    };
    AgentCommand cmd;
    EXPECT(claude_command(c, {}, cmd).empty());
    const std::string settings_file = dir.path().string() + "/claude-settings.json";
    EXPECT(has_arg(cmd, "--settings") && has_arg(cmd, settings_file));
    const json doc = json::parse(read_text(settings_file));
    EXPECT(doc["availableModels"] == json::array({"ornith-1.5-35b-a3b", "coder-iq1_m", "qwen4-35b-a3b"}));
    EXPECT(env_of(cmd, "ANTHROPIC_MODEL") == "ornith-1.5-35b-a3b");
    EXPECT(env_of(cmd, "ANTHROPIC_DEFAULT_HAIKU_MODEL") == "ornith-1.5-35b-a3b");
    EXPECT(env_of(cmd, "ANTHROPIC_DEFAULT_SONNET_MODEL") == "ornith-1.5-35b-a3b");
    EXPECT(env_of(cmd, "ANTHROPIC_DEFAULT_OPUS_MODEL") == "ornith-1.5-35b-a3b");

    // User-supplied --settings (either separate or --settings=...) is respected; tona adds no second --settings
    AgentCommand user_file;
    EXPECT(claude_command(c, {"--settings", "/custom/settings.json"}, user_file).empty());
    EXPECT(std::count(user_file.args.begin(), user_file.args.end(), "--settings") == 1 &&
           has_arg(user_file, "/custom/settings.json"));
    AgentCommand user_eq;
    EXPECT(claude_command(c, {"--settings=/custom/settings.json"}, user_eq).empty());
    EXPECT(!has_arg(user_eq, "--settings") && has_arg(user_eq, "--settings=/custom/settings.json"));

    // Without state_dir, inline JSON is passed directly to --settings
    AgentContext no_state = c;
    no_state.state_dir.clear();
    AgentCommand inline_cmd;
    EXPECT(claude_command(no_state, {}, inline_cmd).empty());
    const auto it = std::find(inline_cmd.args.begin(), inline_cmd.args.end(), "--settings");
    EXPECT(it != inline_cmd.args.end() && it + 1 != inline_cmd.args.end());
    EXPECT(json::parse(*(it + 1))["availableModels"] ==
           json::array({"ornith-1.5-35b-a3b", "coder-iq1_m", "qwen4-35b-a3b"}));

    // merge_catalog_chat_models loads models-catalog.json, deduplicates, puts active first, and filters side models
    std::ofstream(dir.path() / "models-catalog.json")
        << json({
                    {"version", 1},
                    {"models", json::array({{{"id", "qwen4-35b-a3b"}, {"display_name", "Qwen4 35B"}},
                                            {{"id", "cohere-transcribe-2.0"}, {"display_name", "Audio"}},
                                            {{"id", "coder-iq1_m-mmproj"}, {"display_name", "Vision"}}})},
                })
               .dump();
    AgentContext merged;
    merged.model_id = "ornith-1.5-35b-a3b";
    merged.model_name = "Ornith 1.5";
    merged.models = {{"coder-iq1_m", "Coder", 0, true, false, false, false},
                     {"ornith-1.5-35b-a3b", "Ornith 1.5", 0, true, false, true, true}};
    merge_catalog_chat_models(dir.path().string(), "", merged);
    EXPECT(merged.models.size() == 3 && merged.models[0].id == "ornith-1.5-35b-a3b" &&
           merged.models[1].id == "coder-iq1_m" && merged.models[2].id == "qwen4-35b-a3b");
}

void test_claude_effort_tools_and_mode() {
    TempDir dir("agent-claude2");
    AgentContext c = context(dir.path().string());
    c.settings.effort = "low", c.settings.mode = "auto", c.settings.compact = "200k";
    AgentCommand cmd;
    EXPECT(claude_command(c, {}, cmd).empty());
    EXPECT(has_arg(cmd, "auto") && has_arg(cmd, "low") && env_of(cmd, "CLAUDE_CODE_AUTO_COMPACT_WINDOW") == "200k");
    EXPECT(!has_arg(cmd, "--tools"));  // all tools and MCP servers unless asked

    AgentCommand own;
    EXPECT(claude_command(c, {"--effort", "high"}, own).empty());
    EXPECT(!has_arg(own, "low") && has_arg(own, "high"));  // the call names a level: tona adds none
    AgentCommand own_eq;
    EXPECT(claude_command(c, {"--effort=high"}, own_eq).empty() && !has_arg(own_eq, "--effort"));

    c.settings.tools = "lean";
    AgentCommand lean;
    EXPECT(claude_command(c, {}, lean).empty());
    EXPECT(has_arg(lean, "--strict-mcp-config") && has_arg(lean, "Bash,Read,Edit,Write,Glob,Grep"));
    c.settings.tools = "Bash,Read";
    AgentCommand named;
    EXPECT(claude_command(c, {}, named).empty() && has_arg(named, "Bash,Read"));
}

void test_opencode_inline_config() {
    TempDir dir("agent-opencode");
    AgentContext c = context(dir.path().string());
    c.model_id = "other-model", c.model_name = "Other (local)";
    AgentCommand cmd;
    EXPECT(opencode_command(c, {"run", "do it"}, cmd).empty());
    EXPECT(cmd.program == "opencode" && cmd.args == std::vector<std::string>({"run", "do it"}));
    EXPECT(env_of(cmd, "TONA_API_KEY") == "secretkey" && env_of(cmd, "TONA_PROJECT") == "shop");
    EXPECT(env_of(cmd, "OPENCODE_DISABLE_EXTERNAL_SKILLS") == "<unset>");
    const json cfg = json::parse(env_of(cmd, "OPENCODE_CONFIG_CONTENT"));
    const json& p = cfg["provider"]["tona"];
    EXPECT(p["options"]["baseURL"] == "http://127.0.0.1:8676/v1");
    EXPECT(p["options"]["apiKey"] == "{env:TONA_API_KEY}");  // the key is in the environment, not in the config text
    EXPECT(p["options"]["headers"]["X-Tona-Project"] == "{env:TONA_PROJECT}");
    EXPECT(p["options"]["timeout"] == false && p["options"]["chunkTimeout"] == false);
    EXPECT(p["models"]["other-model"]["limit"]["context"] == 262144 &&
           p["models"]["other-model"]["limit"]["output"] == 8192);
    EXPECT(p["models"]["other-model"]["name"] == "Other (local)");
    EXPECT(cfg["model"] == "tona/other-model" && cfg["small_model"] == "tona/other-model");
    EXPECT(cfg["agent"]["title"]["disable"] == true);
    EXPECT(cfg["instructions"][0] == c.hint_file);
    EXPECT(!has(env_of(cmd, "OPENCODE_CONFIG_CONTENT"), "secretkey"));

    EXPECT(!p["models"]["other-model"].contains("modalities") && !p["models"]["other-model"].contains("attachment"));
    c.vision = true;  // the server reads images: OpenCode must offer attachments
    AgentCommand seeing;
    EXPECT(opencode_command(c, {}, seeing).empty());
    const json seen = json::parse(env_of(seeing, "OPENCODE_CONFIG_CONTENT"));
    const json& vm = seen["provider"]["tona"]["models"]["other-model"];
    EXPECT(vm["attachment"] == true && vm["modalities"]["input"] == json::array({"text", "image"}));

    c.settings.tools = "lean";
    AgentCommand lean;
    EXPECT(opencode_command(c, {}, lean).empty());
    EXPECT(env_of(lean, "OPENCODE_DISABLE_EXTERNAL_SKILLS") == "1" &&
           env_of(lean, "OPENCODE_DISABLE_CLAUDE_CODE_SKILLS") == "1");
}

void test_junie_writes_its_model_profile() {
    TempDir dir("agent-junie");
    AgentContext c = context(dir.path().string());
    AgentCommand cmd;
    EXPECT(junie_command(c, {"--task", "x y"}, cmd).empty());
    const std::string models = dir.path().string() + "/junie-models";
    const std::vector<std::string> want = {"--model-location", models,      "--model", "custom:tona",
                                           "--ide-guidelines", c.hint_text, "--task",  "x y"};
    EXPECT(cmd.program == "junie" && cmd.args == want);
    EXPECT(env_of(cmd, "TONA_API_KEY") == "secretkey" && env_of(cmd, "TONA_PROJECT") == "shop");
    const json p = json::parse(read_text(models + "/tona.json"));
    EXPECT(p["baseUrl"] == "http://127.0.0.1:8676/v1/chat/completions" && p["apiType"] == "OpenAICompletion");
    EXPECT(p["apiKey"] == "${TONA_API_KEY}" && p["extraHeaders"]["X-Tona-Project"] == "${TONA_PROJECT}");
    EXPECT(p["extraBody"]["max_tokens"] == 8192 && p["maxContextLength"] == 262144);
}

void test_pi_keeps_the_other_providers() {
    TempDir dir("agent-pi");
    AgentContext c = context(dir.path().string());
    fs::create_directories(c.settings.pi_dir);
    const std::string file = c.settings.pi_dir + "/models.json";
    std::ofstream(file) << R"({"providers": {"mine": {"baseUrl": "http://x"}}, "other": 1})";
    AgentCommand cmd;
    EXPECT(pi_command(c, {"-p", "go"}, cmd).empty());
    const json doc = json::parse(read_text(file));
    EXPECT(doc["providers"]["mine"]["baseUrl"] == "http://x" && doc["other"] == 1);
    const json& t = doc["providers"]["tona"];
    EXPECT(t["api"] == "anthropic-messages" && t["baseUrl"] == "http://127.0.0.1:8676");
    EXPECT(t["apiKey"] == "$TONA_API_KEY" && t["headers"]["X-Tona-Project"] == "$TONA_PROJECT");
    EXPECT(t["models"][0]["contextWindow"] == 262144 && t["models"][0]["maxTokens"] == 16384);
    const std::vector<std::string> want = {
        "--model", "tona/local-model", "--append-system-prompt", c.hint_text, "--thinking", "medium", "-p", "go"};
    EXPECT(cmd.program == "pi" && cmd.args == want);
    AgentCommand own;
    EXPECT(pi_command(c, {"--thinking", "high"}, own).empty() && !has_arg(own, "medium"));
    c.settings.effort = "high";
    AgentCommand high;
    EXPECT(pi_command(c, {}, high).empty() && has_arg(high, "--thinking") && has_arg(high, "high"));

    std::ofstream(file) << "not json";  // a file that cannot be read is left alone
    AgentCommand broken;
    EXPECT(has(pi_command(c, {}, broken), "could not update") && read_text(file) == "not json");

    std::ofstream(file) << "  \n";  // an empty or whitespace-only file is treated as {}
    EXPECT(pi_command(c, {}, broken).empty());

#ifndef _WIN32
    if (::geteuid() != 0) {
        const std::string keep = R"({"providers":{"mine":{"baseUrl":"http://keep"}}})";
        std::ofstream(file) << keep;
        struct ChmodGuard {
            std::string p;
            ~ChmodGuard() { (void)::chmod(p.c_str(), 0600); }
        } guard{file};
        EXPECT(::chmod(file.c_str(), 0000) == 0);
        EXPECT(has(pi_command(c, {}, broken), "could not update"));
        EXPECT(::chmod(file.c_str(), 0600) == 0);
        EXPECT(read_text(file) == keep);
    }
    // A directory in place of models.json must also fail without replacing it
    const fs::path dir_pi = dir.path() / "pi-dir-target";
    fs::create_directories(dir_pi / "models.json");
    c.settings.pi_dir = dir_pi.string();
    EXPECT(has(pi_command(c, {}, broken), "could not update"));
    EXPECT(fs::is_directory(dir_pi / "models.json"));
#endif
}

void test_pi_creates_its_directory_and_file() {
    TempDir dir("agent-pi2");
    AgentContext c = context(dir.path().string());
    AgentCommand cmd;
    EXPECT(pi_command(c, {}, cmd).empty());
    const std::string models_file = c.settings.pi_dir + "/models.json";
    EXPECT(json::parse(read_text(models_file))["providers"].contains("tona"));
#ifndef _WIN32
    struct stat st{};
    EXPECT(::stat(models_file.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    // Updating an existing 0600 models.json keeps 0600 and ignores any pre-planted .tmp symlink.
    const std::string sentinel = dir.path().string() + "/sentinel.txt";
    std::ofstream(sentinel) << "keep";
    const std::string tmp_link = models_file + "." + std::to_string(pid()) + ".tmp";
    fs::create_symlink(sentinel, tmp_link);
    EXPECT(pi_command(c, {}, cmd).empty());
    EXPECT(::stat(models_file.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    EXPECT(read_text(sentinel) == "keep");
#endif
}

void test_pi_and_opencode_expose_all_installed_models() {
    TempDir dir("agent-multi");
    AgentContext c = context(dir.path().string());
    c.model_id = "ornith-1.5-35b-a3b";
    c.model_name = "Ornith 1.5";
    c.models = {
        {"coder-iq1_m", "Qwen3.8 Coder", 262144, true, true, false, false},
        {"ornith-1.5-35b-a3b", "Ornith 1.5", 131072, true, false, true, true},
        {"qwen4-35b-a3b", "Qwen4 35B", 0, true, false, false, false},
    };
    AgentCommand pi_cmd;
    EXPECT(pi_command(c, {}, pi_cmd).empty());
    const json doc = json::parse(read_text(c.settings.pi_dir + "/models.json"));
    const json& models = doc["providers"]["tona"]["models"];
    EXPECT(models.size() == 3);
    EXPECT(models[0]["id"] == "coder-iq1_m" && models[0]["name"] == "Qwen3.8 Coder" && models[0]["reasoning"] == true &&
           models[0]["contextWindow"] == 262144);
    EXPECT(models[1]["id"] == "ornith-1.5-35b-a3b" && models[1]["contextWindow"] == 131072);
    EXPECT(models[2]["id"] == "qwen4-35b-a3b" && models[2]["contextWindow"] == c.n_ctx);
    EXPECT(pi_cmd.args[0] == "--model" && pi_cmd.args[1] == "tona/ornith-1.5-35b-a3b");

    AgentCommand oc_cmd;
    EXPECT(opencode_command(c, {}, oc_cmd).empty());
    const json oc = json::parse(env_of(oc_cmd, "OPENCODE_CONFIG_CONTENT"));
    const json& om = oc["provider"]["tona"]["models"];
    EXPECT(om.size() == 3 && om.contains("coder-iq1_m") && om.contains("ornith-1.5-35b-a3b") &&
           om.contains("qwen4-35b-a3b"));
    EXPECT(om["coder-iq1_m"]["attachment"] == true && !om["ornith-1.5-35b-a3b"].contains("attachment"));
    EXPECT(oc["model"] == "tona/ornith-1.5-35b-a3b");
}

void test_files_that_cannot_be_written_are_errors() {
    TempDir dir("agent-write");
    const std::string d = dir.path().string();
    fs::create_directories(d + "/target/inside");
    EXPECT(has(write_file_atomic(d + "/target", "x"), "cannot replace"));  // a directory is not replaced by a file
    EXPECT(fs::exists(d + "/target/inside"));
#ifndef _WIN32
    if (::geteuid() != 0) {  // root ignores the folder mode
        fs::create_directories(d + "/locked");
        fs::permissions(d + "/locked", fs::perms::owner_read | fs::perms::owner_exec);
        const std::string err = write_file_atomic(d + "/locked/x", "x");
        fs::permissions(d + "/locked", fs::perms::owner_all);
        EXPECT(has(err, "cannot write") && has(err, "Permission denied"));  // the reason comes from the system
    }
#endif
    EXPECT(!fs::exists(d + "/target." + std::to_string(pid()) + ".tmp"));  // the temporary file is gone again
    std::ofstream(d + "/file") << "a file where a directory is needed";
    EXPECT(!write_file_atomic(d + "/file/sub/x", "x").empty());
    AgentContext c = context(d + "/file");  // junie keeps its profile below the state directory
    AgentCommand cmd;
    EXPECT(!junie_command(c, {}, cmd).empty());
}

void test_launcher_program_by_layout() {
    EXPECT(Env::for_checkout("/x").launcher() == tona::install::exe_name("/x/work/build/engine/tona"));
    EXPECT(Env::for_release("/r").launcher() == tona::install::exe_name("/r/current/bin/tona"));
}

void test_agent_names() {
    for (const char* a : {"claude", "opencode", "junie", "pi"}) EXPECT(is_agent(a));
    EXPECT(!is_agent("top") && !is_agent("start") && !is_agent(""));
    AgentCommand cmd;
    EXPECT(has(agent_command("frobnicate", AgentContext{}, {}, cmd), "unknown agent"));
    const std::string hint = hint_text(8676);
    EXPECT(has(hint, "127.0.0.1:8676") && has(hint, "Never stop, kill or restart"));
    EXPECT(!hint.contains('\r') && !hint.contains('\n'));
    std::string cmdline, err;
    EXPECT(build_win_cmdline_checked(R"(C:\tools\junie.cmd)", {"--ide-guidelines", hint_text(8662)}, cmdline, err));
    EXPECT(!cmdline.empty() && err.empty());
    EXPECT(
        build_win_cmdline_checked(R"(C:\tools\claude.cmd)", {"--append-system-prompt", hint_text(8662)}, cmdline, err));
    EXPECT(build_win_cmdline_checked(R"(C:\tools\pi.bat)", {"--append-system-prompt", hint_text(8662)}, cmdline, err));
    EXPECT(!build_win_cmdline_checked(R"(C:\tools\junie.cmd)", {"--ide-guidelines", "line1\nline2"}, cmdline, err));
}

}  // namespace

int main() {
    return run("agent_commands", [] {
        test_project_memory_headers_and_hint();
        test_claude_settings_and_order();
        test_claude_multi_model_settings();
        test_claude_effort_tools_and_mode();
        test_opencode_inline_config();
        test_junie_writes_its_model_profile();
        test_pi_keeps_the_other_providers();
        test_pi_creates_its_directory_and_file();
        test_pi_and_opencode_expose_all_installed_models();
        test_files_that_cannot_be_written_are_errors();
        test_launcher_program_by_layout();
        test_agent_names();
    });
}
