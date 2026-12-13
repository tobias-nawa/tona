// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tests for `tona api` (--show-key, --json, masked output, api_key off, missing key file, usage/help).
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "client/commands/commands.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

namespace fs = std::filesystem;
using namespace tona::client;
using nlohmann::json;

namespace {

struct EnvGuard {
    std::string name;
    std::string old;
    bool had = false;
    explicit EnvGuard(const char* n, const char* val) : name(n) {
        if (const char* cur = std::getenv(n)) old = cur, had = true;
#ifdef _WIN32
        _putenv_s(n, val ? val : "");
#else
        if (val)
            setenv(n, val, 1);
        else
            unsetenv(n);
#endif
    }
    ~EnvGuard() {
#ifdef _WIN32
        _putenv_s(name.c_str(), had ? old.c_str() : "");
#else
        if (had)
            setenv(name.c_str(), old.c_str(), 1);
        else
            unsetenv(name.c_str());
#endif
    }
};

struct ApiRig {
    tona::test::TempDir dir;
    Env env;
    Services svc;
    std::ostringstream out, err;

    explicit ApiRig(const std::string& name) : dir(name) {
        env.repo = dir.path().string();
        env.conf = (dir.path() / "tona.conf").string();
        env.models_dir = (dir.path() / "models").string();
        env.port = 8662;
        fs::create_directories(env.models_dir);
    }

    int run(const std::vector<std::string>& args) {
        out.str(""), out.clear(), err.str(""), err.clear();
        Io io{&out, &err, {}};
        return run_command(args, env, svc, io);
    }
};

void write_text(const fs::path& p, const std::string& content) {
    std::ofstream f(p);
    f << content;
}

void test_masked_and_show_key() {
    ApiRig r("api-key");
    const fs::path key_path = r.dir.path() / "api-key";
    write_text(key_path, "abcd11112222wxyz\n");
    write_text(r.env.conf, "TONA_MODEL_ID=coder-iq1_m\nTONA_API_KEY_FILE=" + key_path.string() + "\n");
    EnvGuard g("TONA_API_KEY_FILE", nullptr);

    EXPECT(is_command("api"));
    EXPECT(r.run({"api"}) == kExitOk);
    const std::string text = r.out.str();
    EXPECT(text.contains("http://127.0.0.1:8662/v1"));
    EXPECT(text.contains("Anthropic endpoint: http://127.0.0.1:8662"));
    EXPECT(text.contains("Model:              coder-iq1_m"));
    EXPECT(text.contains("abcd...wxyz"));
    EXPECT(!text.contains("abcd11112222wxyz"));
    EXPECT(text.contains("tona api --show-key"));
    EXPECT(text.contains("tona claude | tona opencode | tona junie | tona pi"));

    EXPECT(r.run({"api", "--show-key"}) == kExitOk);
    EXPECT(r.out.str().contains("abcd11112222wxyz"));
}

void test_json_and_short_key() {
    ApiRig r("api-json");
    const fs::path key_path = r.dir.path() / "short-key";
    write_text(key_path, "short\r\n");
    write_text(r.env.conf, "TONA_MODEL_ID=ornith-1.5-35b-a3b\n");
    EnvGuard g("TONA_API_KEY_FILE", key_path.string().c_str());

    EXPECT(r.run({"api", "--json"}) == kExitOk);
    const json masked = json::parse(r.out.str());
    EXPECT(masked["openai_endpoint"] == "http://127.0.0.1:8662/v1");
    EXPECT(masked["anthropic_endpoint"] == "http://127.0.0.1:8662");
    EXPECT(masked["model"] == "ornith-1.5-35b-a3b");
    EXPECT(masked["api_key_enabled"] == true);
    EXPECT(masked["api_key_file"] == key_path.string());
    EXPECT(masked["api_key"] == "****");

    EXPECT(r.run({"api", "--json", "--show-key"}) == kExitOk);
    const json revealed = json::parse(r.out.str());
    EXPECT(revealed["api_key"] == "short");
}

void test_key_off_missing_and_usage() {
    ApiRig r("api-edge");
    {
        EnvGuard g("TONA_API_KEY_FILE", (r.dir.path() / "missing-key").string().c_str());

        // Key enabled (default) but file does not exist yet
        EXPECT(r.run({"api"}) == kExitOk);
        EXPECT(r.out.str().contains("not created yet"));
    }

    // Key explicitly disabled via TONA_API_KEY_FILE=none in tona.conf (with env unset)
    {
        EnvGuard g("TONA_API_KEY_FILE", nullptr);
        write_text(r.env.conf, "TONA_API_KEY_FILE=none\n");
        EXPECT(r.run({"api"}) == kExitOk);
        EXPECT(r.out.str().contains("API key:            off"));
        EXPECT(r.run({"api", "--json"}) == kExitOk);
        const json off_j = json::parse(r.out.str());
        EXPECT(off_j["api_key_enabled"] == false && off_j["api_key"].get<std::string>().empty() &&
               off_j["api_key_file"].get<std::string>().empty());
    }

    // Explicit env TONA_API_KEY_FILE overrides TONA_API_KEY_FILE=none in tona.conf
    {
        const fs::path remote_key = r.dir.path() / "remote.key";
        write_text(remote_key, "override-secret-key\n");
        EnvGuard g("TONA_API_KEY_FILE", remote_key.string().c_str());
        EXPECT(r.run({"api", "--json", "--show-key"}) == kExitOk);
        const json ov_j = json::parse(r.out.str());
        EXPECT(ov_j["api_key_enabled"] == true && ov_j["api_key"] == "override-secret-key");
    }

    // Env TONA_API_KEY_FILE=none disables key and never reads ./none from CWD
    {
        const fs::path prev_cwd = fs::current_path();
        write_text(r.dir.path() / "none", "cwd-none-trap\n");
        fs::current_path(r.dir.path());
        EnvGuard g("TONA_API_KEY_FILE", "none");
        const int rc = r.run({"api", "--json", "--show-key"});
        fs::current_path(prev_cwd);
        EXPECT(rc == kExitOk);
        const json none_j = json::parse(r.out.str());
        EXPECT(none_j["api_key_enabled"] == false && none_j["api_key"].get<std::string>().empty());
    }

    // Unknown flag -> usage error; help lists `tona api`
    EXPECT(r.run({"api", "--bogus"}) == kExitUsage);
    EXPECT(r.err.str().contains("tona api [--show-key] [--json]"));
    EXPECT(r.run({"--help"}) == kExitOk && r.out.str().contains("tona api [--show-key] [--json]"));
}

}  // namespace

int main() {
    try {
        test_masked_and_show_key();
        test_json_and_short_key();
        test_key_off_missing_and_usage();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT: %s\n", e.what());
        return 1;
    }
    return tona::test::finish("client_api");
}
