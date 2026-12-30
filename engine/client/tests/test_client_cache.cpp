// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for `tona cache clear|status [--json]` (#74).
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

#include "base/io/httplib_include.h"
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

// The SSD prompt cache: files with our extension and our first four bytes, in the install's folder and in a folder
// outside it (TONA_CACHE_DIR); a file that only has the extension, and any other file, stay
void write_prompt_cache_files(const fs::path& pc, const fs::path& outside) {
    fs::create_directories(pc);
    fs::create_directories(outside);
    const auto write_with_magic = [](const fs::path& p, uint32_t magic, size_t body) {
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&magic), sizeof magic);
        f << std::string(body, 'x');
    };
    write_with_magic(pc / "0000000000000001-0000000000000002.bin", 0x43504549, 2000);
    write_with_magic(pc / "0000000000000001-0000000000000003.seg", 0x53475049, 1000);
    write_with_magic(outside / "0000000000000009-0000000000000001.bin", 0x43504549, 500);
    write_with_magic(pc / "foreign.bin", 0x12345678, 10);
    std::ofstream f(pc / "notes.txt", std::ios::binary);
    f << "keep";
}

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
    env.port = 1;  // nothing listens there: the test never reaches a server that runs on this machine
    const fs::path pc = dir.path() / "prompt-cache";
    const fs::path outside = dir.path() / "elsewhere";
    write_prompt_cache_files(pc, outside);
    env.cache_dir = pc.string();
    const EnvGuard outside_guard("TONA_CACHE_DIR", outside.string().c_str());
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
    EXPECT(has(out.str(), "Lookback cache: 2 files"));
    EXPECT(has(out.str(), "Prompt cache: 3 files (3.4 KiB)"));

    out.str(""), err.str("");
    EXPECT(run_command({"cache", "status", "--json"}, env, svc, io) == kExitOk);
    const auto st = nlohmann::json::parse(out.str());
    EXPECT(st["files"].get<size_t>() == 2);
    EXPECT(st["bytes"].get<size_t>() > 0);
    EXPECT(st["prompt_cache_files"].get<size_t>() == 3);
    EXPECT(st["prompt_cache_bytes"].get<size_t>() == 3500 + 3 * 4);

    // Clear removes only Lookback .json/.tmp files, leaving unrelated files intact
    out.str(""), err.str("");
    EXPECT(run_command({"cache", "clear", "--json"}, env, svc, io) == kExitOk);
    const auto cl = nlohmann::json::parse(out.str());
    EXPECT(cl["removed_files"].get<size_t>() == 2);
    EXPECT(!fs::exists(cache / "0000000000000001.json"));
    EXPECT(!fs::exists(cache / "0000000000000002.json"));
    EXPECT(fs::exists(cache / "unrelated.txt"));
    EXPECT(cl["removed_prompt_cache_files"].get<size_t>() == 3);
    EXPECT(!fs::exists(pc / "0000000000000001-0000000000000002.bin"));
    EXPECT(!fs::exists(pc / "0000000000000001-0000000000000003.seg"));
    EXPECT(!fs::exists(outside / "0000000000000009-0000000000000001.bin"));
    EXPECT(fs::exists(pc / "foreign.bin") && fs::exists(pc / "notes.txt"));

    // Second clear reports 0 files
    out.str(""), err.str("");
    EXPECT(run_command({"cache", "clear"}, env, svc, io) == kExitOk);
    EXPECT(has(out.str(), "Cleared Lookback cache: 0 files"));
    EXPECT(has(out.str(), "Cleared prompt cache: 0 files"));
}

void test_cache_dangling_symlink_and_server_refusal() {
    TempDir dir("client-cache-edge");
    const fs::path cache = dir.path() / "lookback";
    fs::create_directories(cache);
    {
        std::ofstream f(cache / "good.json", std::ios::binary);
        f << R"({"version":1})";
    }
#ifndef _WIN32
    fs::create_symlink(dir.path() / "missing.json", cache / "a_dangling.json");
#endif
    const EnvGuard guard("TONA_LOOKBACK_CACHE_DIR", cache.string().c_str());
    Env env = Env::for_checkout(dir.path().string());
    env.cache_dir = (dir.path() / "empty-pc").string();
    const EnvGuard outside_guard("TONA_CACHE_DIR", "");

    httplib::Server svr;
    svr.Post("/admin/forget", [](const httplib::Request&, httplib::Response& res) {
        res.status = 500;
        res.set_content(R"({"error":"refused"})", "application/json");
    });
    env.port = svr.bind_to_any_port("127.0.0.1");
    std::thread th([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    Services svc;
    std::ostringstream out, err;
    Io io{&out, &err, {}};
    EXPECT(run_command({"cache", "status", "--json"}, env, svc, io) == kExitOk);
    const auto st = nlohmann::json::parse(out.str());
    EXPECT(st["files"].get<size_t>() == 1);
    EXPECT(st["bytes"].get<size_t>() == 13);

    out.str(""), err.str("");
    EXPECT(run_command({"cache", "clear"}, env, svc, io) == kExitFailed);
    EXPECT(has(err.str(), "HTTP 500"));
    EXPECT(!fs::exists(cache / "good.json"));

    svr.stop();
    th.join();
}

}  // namespace

int main() {
    return tona::test::run("test_client_cache", [] {
        test_cache_status_and_clear();
        test_cache_dangling_symlink_and_server_refusal();
    });
}
