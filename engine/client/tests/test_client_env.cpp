// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for TONA_PORT validation across environment variables and tona.conf.
#ifndef _WIN32
#include <unistd.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <utility>

#include "client/env.h"
#include "client/tests/client_testkit.h"
#include "testing/test_support.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

class ScopedPortEnv {
public:
    explicit ScopedPortEnv(const char* value) {
        if (const char* old = std::getenv("TONA_PORT")) old_ = old;
        apply(value);
    }

    ~ScopedPortEnv() { apply(old_ ? old_->c_str() : nullptr); }

    ScopedPortEnv(const ScopedPortEnv&) = delete;
    ScopedPortEnv& operator=(const ScopedPortEnv&) = delete;

private:
    static void apply(const char* value) {
        if (value != nullptr)
            set_env("TONA_PORT", value);
        else
            unset_env("TONA_PORT");
    }

    std::optional<std::string> old_;
};

#ifndef _WIN32
class StderrCapture {
public:
    explicit StderrCapture(fs::path file) : file_(std::move(file)) {
        std::fflush(stderr);
        saved_fd_ = ::dup(::fileno(stderr));
        if (FILE* tmp = std::fopen(file_.string().c_str(), "wb")) {
            ::dup2(::fileno(tmp), ::fileno(stderr));
            std::fclose(tmp);
        }
    }

    ~StderrCapture() { finish(); }

    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;

    std::string finish() {
        if (saved_fd_ >= 0) {
            std::fflush(stderr);
            ::dup2(saved_fd_, ::fileno(stderr));
            ::close(saved_fd_);
            saved_fd_ = -1;
        }
        return read_text(file_.string());
    }

private:
    fs::path file_;
    int saved_fd_ = -1;
};
#endif

void write_conf(const fs::path& repo, const std::string& content) {
    fs::create_directories(repo / "work");
    std::ofstream(repo / "work" / "tona.conf") << content;
}

void test_valid_ports_env_and_conf() {
    TempDir dir("client-env-valid");
    const fs::path repo = dir.path() / "repo";
    fs::create_directories(repo / "work");

    // Default port when neither env nor conf sets TONA_PORT
    {
        const ScopedPortEnv guard(nullptr);
        EXPECT(Env::for_checkout(repo.string()).port == tona::kDefaultPort);
    }

    // Valid TONA_PORT in tona.conf including lower and upper bounds
    for (const int port : {1, 8665, 65535}) {
        write_conf(repo, "TONA_PORT=" + std::to_string(port) + "\n");
        const ScopedPortEnv guard(nullptr);
        EXPECT(Env::for_checkout(repo.string()).port == port);
    }

    // Empty env var is treated as unset and falls back to tona.conf silently
    write_conf(repo, "TONA_PORT=8671\n");
    {
        const ScopedPortEnv guard("");
        EXPECT(Env::for_checkout(repo.string()).port == 8671);
    }

    // Valid env TONA_PORT wins over tona.conf
    for (const int port : {1, 8672, 65535}) {
        const std::string text = std::to_string(port);
        const ScopedPortEnv guard(text.c_str());
        EXPECT(Env::for_checkout(repo.string()).port == port);
    }
}

void test_invalid_conf_falls_back_to_default() {
    TempDir dir("client-env-bad-conf");
    const fs::path repo = dir.path() / "repo";
    const ScopedPortEnv guard(nullptr);

    for (const char* bad : {"", "abc", "8662abc", "0", "-1", "65536", "99999999999999999999", "+8662", " 8662"}) {
        write_conf(repo, std::string("TONA_PORT=") + bad + "\n");
        EXPECT(Env::for_checkout(repo.string()).port == tona::kDefaultPort);
    }
}

void test_invalid_env_warns_and_falls_back() {
    TempDir dir("client-env-bad-env");
    const fs::path repo = dir.path() / "repo";
    write_conf(repo, "TONA_PORT=8675\n");

    const char* bad_values[] = {"abc", "8662abc", "0", "-1", "65536", "99999999999999999999", "+8662", "8662 "};
    for (const char* bad : bad_values) {
        const ScopedPortEnv guard(bad);
#ifndef _WIN32
        StderrCapture cap(dir.path() / "err.log");
#endif
        const Env env = Env::for_checkout(repo.string());
#ifndef _WIN32
        const std::string err = cap.finish();
        EXPECT(has(err, "TONA_PORT:") && has(err, bad) && has(err, "8675"));
#endif
        EXPECT(env.port == 8675);
    }

    // Invalid env with invalid tona.conf falls back to kDefaultPort and warns with 8662
    write_conf(repo, "TONA_PORT=65536\n");
    {
        const ScopedPortEnv guard("abc");
#ifndef _WIN32
        StderrCapture cap(dir.path() / "err-default.log");
#endif
        const Env env = Env::for_checkout(repo.string());
#ifndef _WIN32
        const std::string err = cap.finish();
        EXPECT(has(err, "TONA_PORT:") && has(err, "\"abc\"") && has(err, std::to_string(tona::kDefaultPort)));
#endif
        EXPECT(env.port == tona::kDefaultPort);
    }
}

}  // namespace

int main() {
    return run("client_env", [] {
        test_valid_ports_env_and_conf();
        test_invalid_conf_falls_back_to_default();
        test_invalid_env_warns_and_falls_back();
    });
}
