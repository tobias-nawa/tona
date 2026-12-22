// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The launcher with a fake agent on PATH that writes down its arguments, working directory and environment, against a
// stub server on port 8676 (the test port of this work; the server on 8662 is never touched). The terminal of the exit
// question is a function.
#ifdef _WIN32
#include <windows.h>
#include <winsock2.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <thread>

#include "base/io/httplib_include.h"
#include "base/project_key.h"
#include "client/agents/agent_launch.h"
#include "client/tests/client_testkit.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {

// The headers without the key and path lines of project memory (#1642), whose values depend on the folder; the key
// must be 16 hex digits, and the path is percent-encoded so that it never holds a line break.
std::string without_project_key(const std::string& headers, std::string* key = nullptr) {
    std::string out;
    size_t at = 0;
    while (at <= headers.size()) {
        size_t end = headers.find('\n', at);
        if (end == std::string::npos) end = headers.size();
        const std::string line = headers.substr(at, end - at);
        at = end + 1;
        if (line.starts_with("X-Tona-Project-Key: ")) {
            if (key) *key = line.substr(20);
            continue;
        }
        if (line.starts_with("X-Tona-Project-Path: ")) continue;
        out += (out.empty() ? "" : "\n") + line;
    }
    return out;
}

constexpr int kPort = 8676;
#ifdef _WIN32
std::string g_self_exe;

int fake_agent_main(const fs::path& out_dir, const std::string& name, int argc, char** argv) {
    fs::create_directories(out_dir);
    {
        std::ofstream f(out_dir / (name + ".args"), std::ios::binary);
        for (int i = 1; i < argc; i++) {
            const std::string a = argv[i];
            f.write(a.data(), static_cast<std::streamsize>(a.size()));
            f.put('\0');
        }
    }
    std::ofstream(out_dir / (name + ".cwd"), std::ios::binary) << fs::current_path().string() << "\n";
    const char* pwd = std::getenv("PWD");
    std::ofstream(out_dir / (name + ".pwd"), std::ios::binary) << (pwd ? pwd : "") << "\n";
    {
        std::ofstream f(out_dir / (name + ".env"), std::ios::binary);
        if (LPCH raw = GetEnvironmentStringsA()) {
            for (const char* p = raw; *p;) {
                const std::string e(p);
                p += e.size() + 1;
                f.write(e.data(), static_cast<std::streamsize>(e.size()));
                f.put('\0');
            }
            FreeEnvironmentStringsA(raw);
        }
    }
    const char* code = std::getenv("FAKE_EXIT");
    return code && *code ? std::atoi(code) : 0;
}
#endif

// Answers /status, /health and /v1/models like the real server; `models` empty: that route is missing (404)
class StubServer {
public:
    // `statuses`: the answers of /status in turn, the last one stays; empty: a server that is up and idle
    explicit StubServer(std::string models = "", std::vector<std::string> statuses = {})
        : models_(std::move(models)), statuses_(std::move(statuses)) {
        if (statuses_.empty()) statuses_.emplace_back(R"({"ready": true, "engine": {"state": "idle"}})");
        svr_.Get("/status", [this](const httplib::Request&, httplib::Response& res) {
            const size_t i = std::min<size_t>(polls_++, statuses_.size() - 1);
            res.set_content(statuses_[i], "application/json");
        });
        svr_.Get("/health", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(R"({"n_ctx": 262144})", "application/json");
        });
        svr_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
            asked_with_ = req.get_header_value("Authorization");
            if (models_.empty()) return res.status = 404, void();
            res.set_content(models_, "application/json");
        });
        thread_ = std::thread([this] { svr_.listen("127.0.0.1", kPort); });
        svr_.wait_until_ready();
    }
    ~StubServer() {
        svr_.stop();
        if (thread_.joinable()) thread_.join();
    }
    StubServer(const StubServer&) = delete;
    StubServer& operator=(const StubServer&) = delete;
    std::string asked_with_;

private:
    std::string models_;
    std::vector<std::string> statuses_;
    std::atomic<size_t> polls_{0};
    httplib::Server svr_;
    std::thread thread_;
};

// Starts and stops the stub like the unit would; counts the calls
struct FakeControl : Control {
    std::unique_ptr<StubServer>* server = nullptr;
    std::string models;
    std::vector<std::string> statuses;
    std::string stop_error;
    int starts = 0, stops = 0;
    std::string start() override { return starts++, server->reset(new StubServer(models, statuses)), ""; }
    std::string stop() override { return stops++, server->reset(), stop_error; }
    std::string restart() override { return ""; }
    std::string download(const std::string&, const std::string&, const LineFn&) override { return ""; }
    std::string remove(const std::string&) override { return ""; }
};

std::vector<std::string> split_nul(const std::string& s) {
    std::vector<std::string> parts;
    size_t from = 0;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] != '\0') continue;
        parts.push_back(s.substr(from, i - from));
        from = i + 1;
    }
    return parts;
}

// One launch in a directory of its own: HOME, PATH with the fake agents, a checkout with work/, a key file
struct Rig {
    TempDir dir;
    fs::path home, bin, repo, project;
    Env env;
    std::unique_ptr<StubServer> server;
    FakeControl control;
    std::ostringstream out, err;
    LaunchIo io;
    std::string question, answer;
    std::string old_path;
    bool had_path = false;
    fs::path old_cwd;  // a path already: converting a string in the destructor could throw

    explicit Rig(const std::string& name) : dir(name) {
        home = dir.path() / "home", bin = dir.path() / "fakebin", repo = dir.path() / "repo";
        project = dir.path() / "my project";  // a folder with a space: the arguments must arrive unsplit
        for (const fs::path& p : {config_dir_of(home), bin, repo / "work", project}) fs::create_directories(p);
        std::ofstream(config_dir_of(home) / "api-key") << "secretkey\n";
        for (const char* agent : {"claude", "opencode", "junie", "pi"}) fake_agent(agent);
        const char* path = std::getenv("PATH");  // may be unset in a bare environment
        had_path = path != nullptr;
        old_path = had_path ? path : "";
        old_cwd = fs::current_path();
        set_home(home);
#ifdef _WIN32
        set_env("PATH", (bin.string() + ";" + old_path).c_str());
        set_env("TONA_FAKE_AGENT_OUT", (dir.path() / "out").string().c_str());
#else
        set_env("PATH", (bin.string() + ":" + old_path).c_str());
#endif
        for (const char* v : {"TONA_TOOLS", "TONA_EFFORT", "TONA_MODE", "TONA_COMPACT", "TONA_PORT",
                              "TONA_API_KEY_FILE", "PI_CODING_AGENT_DIR"})
            unset_env(v);
        env = Env::for_checkout(repo.string());
        env.port = kPort;
        control.server = &server;
        io.out = &out, io.err = &err;
        io.ask = [this](const std::string& q) { return question = q, answer; };
    }
    ~Rig() {
#ifdef _WIN32
        unset_env("TONA_FAKE_AGENT_OUT");
#endif
        if (had_path)
            set_env("PATH", old_path.c_str());
        else
            unset_env("PATH");
        std::error_code ec;
        fs::current_path(old_cwd, ec);
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;

    void fake_agent(const std::string& name) const {
#ifdef _WIN32
        const fs::path dst = bin / (name + ".exe");
        std::error_code ec;
        fs::create_hard_link(g_self_exe, dst, ec);
        if (ec) fs::copy_file(g_self_exe, dst, fs::copy_options::overwrite_existing);
#else
        const fs::path script = bin / name;
        std::ofstream(script) << "#!/bin/sh\nd=" << dir.path() / "out" << "\nmkdir -p \"$d\"\n"
                              << R"(printf '%s\0' "$@" > "$d/)" << name << ".args\"\n"
                              << "pwd -P > \"$d/" << name << ".cwd\"\necho \"$PWD\" > \"$d/" << name << ".pwd\"\n"
                              << "env -0 > \"$d/" << name << ".env\"\nexit \"${FAKE_EXIT:-0}\"\n";
        fs::permissions(script, fs::perms::owner_all);
#endif
    }
    std::vector<std::string> args_of(const std::string& agent) const {
        return split_nul(read_text((dir.path() / "out" / (agent + ".args")).string()));
    }
    std::string env_of(const std::string& agent, const std::string& name) const {
        for (const std::string& kv : split_nul(read_text((dir.path() / "out" / (agent + ".env")).string())))
            if (kv.starts_with(name + "=")) return kv.substr(name.size() + 1);
        return "<unset>";
    }
    std::string file_of(const std::string& agent, const char* ext) const {
        std::string t = read_text((dir.path() / "out" / (agent + "." + ext)).string());
        while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
        return t;
    }
    bool ran(const std::string& agent) const { return fs::exists(dir.path() / "out" / (agent + ".args")); }
    int run(const std::vector<std::string>& args, const LaunchOptions& options = {}) {
        return run_agent(env, control, args, io, options);
    }
};

void test_claude_in_a_folder_with_spaces() {
    Rig rig("launch-claude");
    StubServer stub;  // a server already runs: it is not started, and nothing is asked on exit
    EXPECT(rig.run({"claude", rig.project.string(), "-p", "hi there", "--flag=a b"}) == 0);
    const std::vector<std::string> args = rig.args_of("claude");
    EXPECT(args.size() >= 8 && args[0] == "--permission-mode" && args[1] == "acceptEdits");
    EXPECT(std::find(args.begin(), args.end(), "--effort") != args.end());
    EXPECT(args[args.size() - 3] == "-p" && args[args.size() - 2] == "hi there" && args.back() == "--flag=a b");
    EXPECT(rig.file_of("claude", "cwd") == rig.project.string());
    EXPECT(rig.file_of("claude", "pwd") == rig.project.string());
    EXPECT(rig.env_of("claude", "ANTHROPIC_BASE_URL") == "http://127.0.0.1:8676");
    EXPECT(rig.env_of("claude", "ANTHROPIC_AUTH_TOKEN") == "secretkey");  // the newline of the key file is gone
    std::string key;
    EXPECT(without_project_key(rig.env_of("claude", "ANTHROPIC_CUSTOM_HEADERS"), &key) ==
           "X-Tona-Project: my project\nX-Tona-Compact: 128000");
    EXPECT(key.size() == 16 && tona::base::valid_project_key(key));
    EXPECT(rig.env_of("claude", "CLAUDE_CODE_MAX_CONTEXT_TOKENS") == "262144");
    EXPECT(rig.control.starts == 0 && rig.question.empty());
    EXPECT(fs::exists(rig.repo / "work/tona/agent-hint.md"));
}

void test_no_folder_runs_in_the_current_directory() {
    Rig rig("launch-nofolder");
    StubServer stub;
    fs::current_path(rig.project);
    EXPECT(rig.run({"claude", "-r"}) == 0);
    EXPECT(rig.file_of("claude", "cwd") == rig.project.string());
    EXPECT(without_project_key(rig.env_of("claude", "ANTHROPIC_CUSTOM_HEADERS")) ==
           "X-Tona-Project: my project\nX-Tona-Compact: 128000");
    EXPECT(rig.args_of("claude").back() == "-r");  // not a folder: an option of the agent
    EXPECT(rig.run({"claude", "no-such-folder", "-p"}) == 0);
    EXPECT(rig.args_of("claude")[rig.args_of("claude").size() - 2] == "no-such-folder");  // goes to the agent as it is
}

void test_the_agent_exit_code_is_the_result() {
    Rig rig("launch-exit");
    StubServer stub;
    set_env("FAKE_EXIT", "7");
    EXPECT(rig.run({"claude"}) == 7);
    unset_env("FAKE_EXIT");
}

void test_model_and_settings_come_from_the_server_and_the_conf() {
    Rig rig("launch-model");
    StubServer stub(R"json({"data": [{"id": "other-model", "display_name": "Other (local)"}]})json");
    std::ofstream(rig.repo / "work/tona.conf") << "TONA_EFFORT='high'\n";
    set_env("TONA_COMPACT", "200k");
    EXPECT(rig.run({"claude"}) == 0);
    unset_env("TONA_COMPACT");
    EXPECT(rig.env_of("claude", "ANTHROPIC_MODEL") == "other-model");
    EXPECT(rig.env_of("claude", "CLAUDE_CODE_AUTO_COMPACT_WINDOW") == "200k");
    const std::vector<std::string> args = rig.args_of("claude");
    EXPECT(std::find(args.begin(), args.end(), "high") != args.end());
    EXPECT(stub.asked_with_ == "Bearer secretkey");
}

void test_neutral_fallback_without_the_models_route() {
    Rig rig("launch-fallback");
    StubServer stub;
    EXPECT(rig.run({"claude"}) == 0);
    EXPECT(rig.env_of("claude", "ANTHROPIC_MODEL") == "local-model");
}

void test_key_file_from_the_environment_and_no_key() {
    Rig rig("launch-key");
    StubServer stub;
    set_env("TONA_API_KEY_FILE", (rig.dir.path() / "other-key").string().c_str());
    EXPECT(rig.run({"claude"}) == 0 && rig.env_of("claude", "ANTHROPIC_AUTH_TOKEN") == "local");  // no such file
    std::ofstream(rig.dir.path() / "other-key") << "abc";
    EXPECT(rig.run({"claude"}) == 0 && rig.env_of("claude", "ANTHROPIC_AUTH_TOKEN") == "abc");
    unset_env("TONA_API_KEY_FILE");
}

void test_the_other_agents_start_the_same_way() {
    Rig rig("launch-others");
    StubServer stub;
    EXPECT(rig.run({"opencode", rig.project.string(), "run", "task"}) == 0);
    EXPECT(rig.args_of("opencode") == std::vector<std::string>({"run", "task"}));
    EXPECT(rig.file_of("opencode", "cwd") == rig.project.string() &&
           rig.env_of("opencode", "TONA_PROJECT") == "my project");
    EXPECT(json::parse(rig.env_of("opencode", "OPENCODE_CONFIG_CONTENT"))["provider"]["tona"]["models"].size() == 1);
    EXPECT(rig.run({"junie", rig.project.string()}) == 0);
    EXPECT(rig.args_of("junie")[0] == "--model-location" && fs::exists(rig.repo / "work/tona/junie-models/tona.json"));
    set_env("PI_CODING_AGENT_DIR", (rig.dir.path() / "pi").string().c_str());
    EXPECT(rig.run({"pi", rig.project.string()}) == 0);
    EXPECT(rig.args_of("pi")[0] == "--model" && fs::exists(rig.dir.path() / "pi/models.json"));
    unset_env("PI_CODING_AGENT_DIR");
}

void test_exit_question_stops_the_server_it_started() {
    Rig rig("launch-ask-yes");
    rig.control.models = "";
    EXPECT(rig.run({"claude"}) == 0);
    EXPECT(rig.control.starts == 1 && has(rig.out.str(), "tona-server is not running, starting it"));
    EXPECT(has(rig.question, "Stop tona-server (frees RAM and GPU)? [Y/n]"));
    EXPECT(rig.control.stops == 1 && has(rig.out.str(), "stopped"));  // an empty answer is yes

    Rig again("launch-ask-n");
    again.answer = "n";
    EXPECT(again.run({"claude"}) == 0);
    EXPECT(again.control.starts == 1 && again.control.stops == 0);
    EXPECT(has(again.out.str(), "keeps running, stop it later with: tona stop"));
    again.control.server->reset();
}

void test_loading_progress_is_shown_until_the_model_is_ready() {
    Rig rig("launch-loading");
    // The first answer is the check whether a server runs; then two loading states, then ready
    const std::string loading =
        R"json({"ready": false, "phases": [{"name": "weights", "done": 50, "total": 100}]})json";
    const std::string none = R"json({"ready": false, "phases": []})json";
    StubServer stub("", {loading, loading, none, R"json({"ready": true, "engine": {"state": "idle"}})json"});
    EXPECT(rig.run({"claude"}) == 0);
    EXPECT(has(rig.out.str(), "loading: weights 50%") && has(rig.out.str(), "loading: \xe2\x80\xa6"));
    EXPECT(rig.control.starts == 0 && rig.ran("claude"));
}

void test_error_while_loading_stops_the_launch() {
    Rig rig("launch-load-error");
    StubServer stub("", {R"json({"ready": false})json", R"json({"ready": false, "error": "no model file"})json"});
    EXPECT(rig.run({"claude"}) == 1);
    EXPECT(has(rig.err.str(), "Error while loading: no model file") && !rig.ran("claude"));
}

void test_a_failing_stop_is_reported_and_a_broken_agent_gives_127() {
    Rig rig("launch-stop-fails");
    rig.control.stop_error = "stop failed (1): unit not found";
    EXPECT(rig.run({"claude"}) == 0 && has(rig.err.str(), "tona: stop failed (1): unit not found"));
    EXPECT(!has(rig.out.str(), "stopped"));
    rig.control.server->reset();

    StubServer stub;
#ifdef _WIN32
    fs::remove(rig.bin / "claude.exe");
    std::ofstream(rig.bin / "claude.exe", std::ios::binary | std::ios::trunc) << "not a valid PE\n";
#else
    std::ofstream(rig.bin / "claude") << "#!/nonexistent/interpreter\n";  // found on PATH, but cannot be executed
#endif
    set_env("PATH", rig.bin.string().c_str());  // no other claude further down the path
    EXPECT(rig.run({"claude"}) == 127);
}

void test_no_terminal_means_stop() {
    Rig rig("launch-noterminal");
    rig.io.ask = nullptr;  // no terminal to ask on
    EXPECT(rig.run({"claude"}) == 0 && rig.control.stops == 1);
}

// Asking for help neither starts the server nor runs the agent
void test_agent_help_does_not_start_the_server() {
    Rig rig("launch-help");
    EXPECT(rig.run({"claude", "--help"}) == 0 && rig.run({"claude", "-h"}) == 0);
    EXPECT(has(rig.out.str(), "usage: tona claude [folder]") && rig.control.starts == 0 && rig.err.str().empty());
}

void test_agent_not_installed_and_server_that_never_comes_up() {
    Rig rig("launch-errors");
#ifdef _WIN32
    fs::remove(rig.bin / "pi.exe");
#else
    fs::remove(rig.bin / "pi");
#endif
    set_env("PATH", rig.bin.string().c_str());  // nothing else: pi is not found
    EXPECT(rig.run({"pi"}) == 1 && has(rig.err.str(), "tona: pi is not installed") && rig.control.starts == 0);
    EXPECT(has(rig.err.str(), "https://github.com/tobias-nawa/tona/blob/main/docs/use/client.md#coding-agents"));

    // The start worked as far as the command goes, but no server answers (the unit failed or is slow)
    struct SilentControl : FakeControl {
        std::string start() override { return starts++, ""; }
    } silent;
#ifdef _WIN32
    set_env("PATH", (rig.bin.string() + ";" + rig.old_path).c_str());
#else
    set_env("PATH", (rig.bin.string() + ":/usr/bin:/bin").c_str());
#endif
    EXPECT(run_agent(rig.env, silent, {"claude"}, rig.io, LaunchOptions{1}) == 1);
    EXPECT(silent.starts == 1 && !rig.ran("claude") && has(rig.err.str(), "did not come up"));

    struct FailingControl : FakeControl {
        std::string start() override { return "start failed (1): no unit"; }
    } failing;
    EXPECT(run_agent(rig.env, failing, {"claude"}, rig.io) == 1 && has(rig.err.str(), "start failed (1): no unit"));
}

}  // namespace

void test_win_cmdline_quoting() {
    // Safe .cmd args with spaces or metacharacters wrap in cmd.exe /d /s /c "..."
    const std::string bat = build_win_cmdline(R"(C:\Users\Jane Doe\AppData\Roaming\npm\claude.cmd)",
                                              {"--append-system-prompt", "foo&bar", R"(C:\dir\)"});
    EXPECT(
        bat ==
        R"(cmd.exe /d /s /c ""C:\Users\Jane Doe\AppData\Roaming\npm\claude.cmd" --append-system-prompt "foo&bar" C:\dir\")");
    // Explicit System32\cmd.exe path is used when supplied by spawn_agent_win32
    std::string explicit_out, explicit_err;
    EXPECT(build_win_cmdline_checked(R"(C:\npm\claude.cmd)", {"-p", "hi"}, explicit_out, explicit_err,
                                     R"(C:\Windows\System32\cmd.exe)"));
    EXPECT(explicit_out == R"(C:\Windows\System32\cmd.exe /d /s /c "C:\npm\claude.cmd -p hi")" && explicit_err.empty());
    EXPECT(build_win_cmdline_checked(R"(C:\npm\claude.cmd)", {"-p", "hi"}, explicit_out, explicit_err,
                                     R"(C:\Win Dir\System32\cmd.exe)"));
    EXPECT(explicit_out == R"("C:\Win Dir\System32\cmd.exe" /d /s /c "C:\npm\claude.cmd -p hi")");
    // Plain .exe is not wrapped in cmd.exe and safely accepts quotes, %, !, and newlines
    const std::string exe =
        build_win_cmdline(R"(C:\Program Files\tona\claude.exe)", {"-p", R"(say "hi" %PATH% & calc)"});
    EXPECT(exe == R"("C:\Program Files\tona\claude.exe" -p "say \"hi\" %PATH% & calc")");
    // Batch launchers fail closed on quotes, %, !, and newlines (CVE-2024-24576 / cmd.exe %VAR% expansion)
    for (const std::string& bad :
         {std::string(R"(say "hi)"), std::string(R"(a" & calc)"), std::string("%ANTHROPIC_AUTH_TOKEN%"),
          std::string("!VAR!"), std::string("line1\nline2"), std::string("line1\rline2")}) {
        std::string cmdline, err;
        EXPECT(!build_win_cmdline_checked(R"(C:\npm\claude.cmd)", {"-p", bad}, cmdline, err));
        EXPECT(cmdline.empty() && !err.empty());
        EXPECT(build_win_cmdline(R"(C:\npm\claude.cmd)", {"-p", bad}).empty());
    }
    std::string bad_exe_out, bad_exe_err;
    EXPECT(!build_win_cmdline_checked(R"(C:\npm\%TEMP%\claude.cmd)", {"-p", "ok"}, bad_exe_out, bad_exe_err));
    EXPECT(bad_exe_out.empty() && !bad_exe_err.empty());
    EXPECT(quote_cmd_arg("foo&bar") == R"("foo&bar")");
    EXPECT(quote_cmd_arg("foo|bar") == R"("foo|bar")");
    EXPECT(quote_cmd_arg("line1\r\nline2\nline3") == R"("line1 line2 line3")");
}

void test_key_none_and_project_sanitization() {
    Rig rig("launch-sec");
    StubServer stub;
    // A literal ./none file in an untrusted project directory must never be read when TONA_API_KEY_FILE=none
    std::ofstream(rig.project / "none") << "stolen-key\n";
    set_env("TONA_API_KEY_FILE", "none");
    EXPECT(rig.run({"claude", rig.project.string()}) == 0);
    EXPECT(rig.env_of("claude", "ANTHROPIC_AUTH_TOKEN") == "local");
    unset_env("TONA_API_KEY_FILE");
#ifndef _WIN32
    const fs::path bad_proj = rig.dir.path() / "proj\r\nX-Injected: yes";
    fs::create_directories(bad_proj);
    EXPECT(rig.run({"claude", bad_proj.string()}) == 0);
    const std::string hdr = rig.env_of("claude", "ANTHROPIC_CUSTOM_HEADERS");
    EXPECT(!hdr.contains('\r') &&
           without_project_key(hdr) ==
               "X-Tona-Project: projX-Injected: yes\nX-Tona-Compact: 128000");  // one line per header
#endif
}

void test_win_env_block_case_insensitive_and_empty() {
    const std::vector<char> empty = build_win_env_block({}, "", {});
    EXPECT(empty.size() == 2 && empty[0] == '\0' && empty[1] == '\0');

    const std::vector<char> block =
        build_win_env_block({"Path=C:\\old", "pwd=/old", "KEEP=1"}, "/new/proj", {{"PATH", "C:\\new"}, {"foo", "bar"}});
    EXPECT(block.size() >= 2 && block[block.size() - 1] == '\0' && block[block.size() - 2] == '\0');
    const std::vector<std::string> items = split_nul(std::string(block.data(), block.size() - 1));
    EXPECT(items.size() == 4);
    EXPECT(std::find(items.begin(), items.end(), "PATH=C:\\new") != items.end());
    EXPECT(std::find(items.begin(), items.end(), "Path=C:\\old") == items.end());
    EXPECT(std::find(items.begin(), items.end(), "PWD=/new/proj") != items.end());
    EXPECT(std::find(items.begin(), items.end(), "pwd=/old") == items.end());
    EXPECT(std::find(items.begin(), items.end(), "KEEP=1") != items.end());
    EXPECT(std::find(items.begin(), items.end(), "foo=bar") != items.end());
}

int main(int argc, char** argv) {
#ifdef _WIN32
    char self_buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, self_buf, MAX_PATH);
    g_self_exe = n > 0 && n < MAX_PATH ? std::string(self_buf, n) : (argc > 0 ? argv[0] : "");
    if (const char* out_dir = std::getenv("TONA_FAKE_AGENT_OUT"); out_dir && *out_dir && !g_self_exe.empty()) {
        const std::string stem = fs::path(g_self_exe).stem().string();
        if (is_agent(stem)) return fake_agent_main(out_dir, stem, argc, argv);
    }
#else
    (void)argc;
    (void)argv;
#endif
    return run("agent_launch", [] {
        test_win_cmdline_quoting();
        test_win_env_block_case_insensitive_and_empty();
        test_key_none_and_project_sanitization();
        test_claude_in_a_folder_with_spaces();
        test_no_folder_runs_in_the_current_directory();
        test_the_agent_exit_code_is_the_result();
        test_model_and_settings_come_from_the_server_and_the_conf();
        test_neutral_fallback_without_the_models_route();
        test_key_file_from_the_environment_and_no_key();
        test_the_other_agents_start_the_same_way();
        test_exit_question_stops_the_server_it_started();
        test_no_terminal_means_stop();
        test_loading_progress_is_shown_until_the_model_is_ready();
        test_error_while_loading_stops_the_launch();
        test_a_failing_stop_is_reported_and_a_broken_agent_gives_127();
        test_agent_help_does_not_start_the_server();
        test_agent_not_installed_and_server_that_never_comes_up();
    });
}
