// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for tona-server CLI action dispatch, version detection, and strict option parsing (#839).
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "server/cli/server_cli.h"
#include "testing/test_support.h"

namespace {

using tona::server::CliAction;
using tona::server::ServerOptions;

struct EnvGuard {
    std::vector<std::string> names;
    explicit EnvGuard(std::vector<std::string> n) : names(std::move(n)) {
        for (const auto& k : names) tona::test::unset_env(k.c_str());
    }
    ~EnvGuard() {
        for (const auto& k : names) tona::test::unset_env(k.c_str());
    }
};

int parse_vec(const std::vector<std::string>& args, ServerOptions& opt, std::string& err) {
    std::vector<const char*> ptrs;
    ptrs.reserve(args.size());
    for (const auto& s : args) ptrs.push_back(s.c_str());
    err.clear();
    return tona::server::parse_server_options(static_cast<int>(ptrs.size()), ptrs.data(), opt, &err);
}

CliAction classify_vec(const std::vector<std::string>& args) {
    std::vector<const char*> ptrs;
    ptrs.reserve(args.size());
    for (const auto& s : args) ptrs.push_back(s.c_str());
    return tona::server::classify_cli_action(static_cast<int>(ptrs.size()), ptrs.data());
}

void test_cli_actions_and_version() {
    EXPECT(classify_vec({"tona-server"}) == CliAction::UsageError);
    EXPECT(classify_vec({"tona-server", "--help"}) == CliAction::Help);
    EXPECT(classify_vec({"tona-server", "-h"}) == CliAction::Help);
    EXPECT(classify_vec({"tona-server", "--version"}) == CliAction::Version);
    EXPECT(classify_vec({"tona-server", "-V"}) == CliAction::Version);
    EXPECT(classify_vec({"tona-server", "--list-backends"}) == CliAction::ListBackends);
    EXPECT(classify_vec({"tona-server", "model.gguf"}) == CliAction::Run);
    EXPECT(classify_vec({"tona-server", "model.gguf", "--port", "9000"}) == CliAction::Run);
    EXPECT(classify_vec({"tona-server", "--models-dir", "/tmp/models", "--port", "9000"}) == CliAction::Run);

    // Without a versions/ folder in the path the compiled-in release version applies (TONA_VERSION), else "dev"
#if defined(TONA_BUILD_VERSION)
    const std::string no_folder = TONA_BUILD_VERSION;
#else
    const std::string no_folder = "dev";
#endif
    EXPECT(tona::server::detect_server_version(nullptr) == no_folder);
    EXPECT(tona::server::detect_server_version("") == no_folder);
    EXPECT(tona::server::detect_server_version("/usr/local/bin/tona-server") == no_folder);
    EXPECT(tona::server::detect_server_version("/home/u/.local/share/tona/versions/1.4.2/bin/tona-server") == "1.4.2");
    EXPECT(tona::server::detect_server_version("C:\\tona\\versions\\2.0.0-rc1\\bin\\tona-server.exe") == "2.0.0-rc1");
    // Compile-time fallback applies outside /versions/<ver>/; /versions/ layout still takes precedence
    EXPECT(tona::server::detect_server_version("/opt/homebrew/bin/tona-server", "1.5.0") == "1.5.0");
    EXPECT(tona::server::detect_server_version(nullptr, "1.5.0") == "1.5.0");
    EXPECT(tona::server::detect_server_version("", "") == "dev");
    EXPECT(tona::server::detect_server_version("/home/u/.local/share/tona/versions/1.4.2/bin/tona-server", "1.5.0") ==
           "1.4.2");
    EXPECT(tona::server::detect_server_version("/home/u/.local/share/tona/versions/tona-server", "1.5.0") == "1.5.0");
}

void test_valid_options_and_env_defaults(const tona::test::TempDir& dir) {
    EnvGuard guard({"TONA_BACKEND", "TONA_MODELS_CATALOG", "TONA_MODELS_DIR", "TONA_IDLE_UNLOAD_S", "TONA_IDLE_EXIT_S",
                    "TONA_LAZY_LOAD"});
    tona::test::set_env("TONA_BACKEND", "cpu");
    tona::test::set_env("TONA_MODELS_CATALOG", "/env/cat.json");
    tona::test::set_env("TONA_MODELS_DIR", "/env/models");
    tona::test::set_env("TONA_IDLE_UNLOAD_S", "45");
    tona::test::set_env("TONA_IDLE_EXIT_S", "120");
    tona::test::set_env("TONA_LAZY_LOAD", "1");

    ServerOptions env_opt;
    std::string err;
    EXPECT(parse_vec({"tona-server", "m.gguf"}, env_opt, err) == 0);
    EXPECT(err.empty());
    EXPECT(env_opt.backend == "cpu");
    EXPECT(env_opt.models_catalog_path == "/env/cat.json");
    EXPECT(env_opt.models_dir == "/env/models");
    EXPECT(env_opt.idle_unload_s == 45);
    EXPECT(env_opt.idle_exit_s == 120);
    EXPECT(env_opt.lazy_load);

    const std::filesystem::path key_file = dir.path() / "api.txt";
    std::ofstream(key_file) << "aaaaaaaaaaaaaaaa\n";

    ServerOptions opt;
    const int rc = parse_vec({"tona-server",
                              "m.gguf",
                              "--host",
                              "0.0.0.0",
                              "--port",
                              "9090",
                              "--ctx",
                              "32768",
                              "--dflash",
                              "df.gguf",
                              "--mtp",
                              "mtp.gguf",
                              "--backend",
                              "hip",
                              "--mmproj",
                              "mm.gguf",
                              "--profile",
                              "exp.bin",
                              "--models-catalog",
                              "c.json",
                              "--models-dir",
                              "mdir",
                              "--idle-unload",
                              "0",
                              "--idle-exit",
                              "-1",
                              "--thinking",
                              "on",
                              "--api-key-file",
                              key_file.string(),
                              "--no-vision",
                              "--lazy-load",
                              "--allow-no-auth"},
                             opt, err);
    EXPECT(rc == 0);
    EXPECT(err.empty());
    EXPECT(opt.host == "0.0.0.0" && opt.port == 9090 && opt.ctx == 32768);
    EXPECT(opt.dflash_path == "df.gguf" && opt.mtp_path == "mtp.gguf");
    EXPECT(opt.backend == "hip" && opt.mmproj_path == "mm.gguf" && opt.profile_path == "exp.bin");
    EXPECT(opt.models_catalog_path == "c.json" && opt.models_dir == "mdir");
    EXPECT(opt.idle_unload_s == 0 && opt.idle_exit_s == -1);
    EXPECT(opt.think_default && !opt.vision && opt.lazy_load && opt.allow_no_auth);
    EXPECT(opt.api_key == "aaaaaaaaaaaaaaaa");
}

void test_unknown_and_missing_value_flags() {
    EnvGuard guard({"TONA_BACKEND", "TONA_MODELS_CATALOG", "TONA_MODELS_DIR", "TONA_IDLE_UNLOAD_S", "TONA_IDLE_EXIT_S",
                    "TONA_LAZY_LOAD"});
    ServerOptions opt;
    std::string err;

    // Unknown flag in the middle
    EXPECT(parse_vec({"tona-server", "m.gguf", "--bogus", "1", "--port", "8000"}, opt, err) == 2);
    EXPECT(err.contains("unknown option --bogus"));

    // Unknown flag at the very end of argv (previously silently ignored!)
    EXPECT(parse_vec({"tona-server", "m.gguf", "--port", "8000", "--trailing-typo"}, opt, err) == 2);
    EXPECT(err.contains("unknown option --trailing-typo"));

    // Known value-taking flags missing their value at end of argv
    const std::vector<std::string> value_flags = {
        "--host",    "--port",           "--ctx",        "--dflash",      "--mtp",       "--backend",  "--mmproj",
        "--profile", "--models-catalog", "--models-dir", "--idle-unload", "--idle-exit", "--thinking", "--api-key-file",
    };
    for (const std::string& flag : value_flags) {
        ServerOptions o;
        EXPECT(parse_vec({"tona-server", "m.gguf", flag}, o, err) == 2);
        EXPECT(err.contains("option " + flag + " requires a value"));
    }
}

void test_numeric_and_thinking_validation(const tona::test::TempDir& dir) {
    EnvGuard guard({"TONA_BACKEND", "TONA_MODELS_CATALOG", "TONA_MODELS_DIR", "TONA_IDLE_UNLOAD_S", "TONA_IDLE_EXIT_S",
                    "TONA_LAZY_LOAD"});
    ServerOptions opt;
    std::string err;

    EXPECT(parse_vec({"tona-server", "m.gguf", "--port", "abc"}, opt, err) == 2);
    EXPECT(err.contains("--port"));
    EXPECT(parse_vec({"tona-server", "m.gguf", "--ctx", "16k"}, opt, err) == 2);
    EXPECT(err.contains("--ctx"));
    EXPECT(parse_vec({"tona-server", "m.gguf", "--idle-unload", "-1"}, opt, err) == 2);
    EXPECT(err.contains("--idle-unload"));
    EXPECT(parse_vec({"tona-server", "m.gguf", "--idle-exit", "-2"}, opt, err) == 2);
    EXPECT(err.contains("--idle-exit"));

    EXPECT(parse_vec({"tona-server", "m.gguf", "--thinking", "on"}, opt, err) == 0);
    EXPECT(opt.think_default);
    EXPECT(parse_vec({"tona-server", "m.gguf", "--thinking", "off"}, opt, err) == 0);
    EXPECT(!opt.think_default);
    EXPECT(parse_vec({"tona-server", "m.gguf", "--thinking", "maybe"}, opt, err) == 2);
    EXPECT(err.contains("--thinking: expected \"on\" or \"off\", got \"maybe\""));

    const std::filesystem::path short_key = dir.path() / "short.key";
    std::ofstream(short_key) << "too-short\n";
    EXPECT(parse_vec({"tona-server", "m.gguf", "--api-key-file", short_key.string()}, opt, err) == 2);
    EXPECT(err.contains("shorter than 16"));

    // Audio-only invocation without positional MODEL.gguf parses options starting at argv[1].
    ServerOptions audio_opt;
    EXPECT(parse_vec({"tona-server", "--models-dir", "/audio/models", "--port", "8777"}, audio_opt, err) == 0);
    EXPECT(err.empty() && audio_opt.model_path.empty() && audio_opt.models_dir == "/audio/models" &&
           audio_opt.port == 8777);
    EXPECT(parse_vec({"tona-server", "--bogus-first"}, audio_opt, err) == 2);
    EXPECT(err.contains("unknown option --bogus-first"));
}

}  // namespace

int main() {
    return tona::test::run("server_cli", [] {
        const tona::test::TempDir dir("server-cli");
        test_cli_actions_and_version();
        test_valid_options_and_env_defaults(dir);
        test_unknown_and_missing_value_flags();
        test_numeric_and_thinking_validation(dir);
    });
}
