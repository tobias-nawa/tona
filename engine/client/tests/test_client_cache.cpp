// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for `tona cache clear|status [--json]` (#74).
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "client/commands/commands.h"
#include "client/tests/client_testkit.h"
#include "third_party/nlohmann/json.hpp"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

void set_env_var(const char* key, const char* val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

struct EnvGuard {
    std::string key;
    std::string old_val;
    bool had_old = false;
    explicit EnvGuard(std::string k, const char* val) : key(std::move(k)) {
        if (const char* cur = std::getenv(key.c_str())) {
            had_old = true;
            old_val = cur;
        }
        set_env_var(key.c_str(), val);
    }
    ~EnvGuard() { set_env_var(key.c_str(), had_old ? old_val.c_str() : nullptr); }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

void test_cache_status_and_clear() {
    TempDir dir("client-cache");
    const fs::path cache = dir.path() / "lookback";
    fs::create_directories(cache);
    {
        std::ofstream f1(cache / "0000000000000001.json", std::ios::binary);
        f1 << R"({"version":1})";
        std::ofstream f2(cache / "0000000000000002.json", std::ios::binary);
        f2 << R"({"version":1,"extra":true})";
        std::ofstream keep(cache / "unrelated.txt", std::ios::binary);
        keep << "keep";
    }

    const EnvGuard guard("TONA_LOOKBACK_CACHE_DIR", cache.string().c_str());
    Env env = Env::for_checkout(dir.path().string());
    Services svc;
    std::ostringstream out;
    std::ostringstream err;
    Io io{&out, &err, {}};

    EXPECT(is_command("cache"));

    // Usage check
    EXPECT(run_command({"cache"}, env, svc, io) == kExitUsage);
    EXPECT(has(err.str(), "usage: tona cache"));

    // Status text & JSON
    out.str(""), err.str("");
    EXPECT(run_command({"cache", "status"}, env, svc, io) == kExitOk);
    EXPECT(has(out.str(), "2 files"));

    out.str(""), err.str("");
    EXPECT(run_command({"cache", "status", "--json"}, env, svc, io) == kExitOk);
    const auto st = nlohmann::json::parse(out.str());
    EXPECT(st["files"].get<size_t>() == 2);
    EXPECT(st["bytes"].get<size_t>() > 0);

    // Clear removes only Lookback .json/.tmp files, leaving unrelated files intact
    out.str(""), err.str("");
    EXPECT(run_command({"cache", "clear", "--json"}, env, svc, io) == kExitOk);
    const auto cl = nlohmann::json::parse(out.str());
    EXPECT(cl["removed_files"].get<size_t>() == 2);
    EXPECT(!fs::exists(cache / "0000000000000001.json"));
    EXPECT(!fs::exists(cache / "0000000000000002.json"));
    EXPECT(fs::exists(cache / "unrelated.txt"));

    // Second clear reports 0 files
    out.str(""), err.str("");
    EXPECT(run_command({"cache", "clear"}, env, svc, io) == kExitOk);
    EXPECT(has(out.str(), "0 files"));
}

}  // namespace

int main() {
    return tona::test::run("test_client_cache", [] { test_cache_status_and_clear(); });
}
