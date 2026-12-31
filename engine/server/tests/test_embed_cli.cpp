// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end CLI tests for tona-embed and tona-server in embedding mode on a synthetic tiny Qwen3-Embedding GGUF.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#endif

#include "base/io/httplib_include.h"
#include "testing/free_port.h"
#include "testing/qwen3_embed_fixture.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

namespace {

using nlohmann::json;

int run_proc(const std::string& bin, const std::vector<std::string>& args) {
#ifdef _WIN32
    std::vector<const char*> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(bin.c_str());
    for (const auto& a : args) argv.push_back(a.c_str());
    argv.push_back(nullptr);
    return (int)_spawnv(_P_WAIT, bin.c_str(), argv.data());
#else
    const pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        std::vector<char*> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char*>(bin.c_str()));
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        execv(bin.c_str(), argv.data());
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

void test_tona_embed_cli(const std::string& bin, const std::string& model, const tona::test::TempDir& dir) {
    const auto in_path = dir.path() / "texts.jsonl";
    const auto out_path = dir.path() / "vecs.jsonl";
    const auto ids_path = dir.path() / "ids.jsonl";
    {
        std::ofstream f(in_path);
        f << "\"hello world\"\n\"test embed\"\n";
    }
    EXPECT(run_proc(bin, {model, "--in", in_path.string(), "--out", out_path.string(), "--ids-out", ids_path.string(),
                          "--backend", "cpu", "--repeat", "1"}) == 0);
    {
        std::ifstream vf(out_path);
        std::string line;
        int n = 0;
        while (std::getline(vf, line)) {
            if (line.empty()) continue;
            const json row = json::parse(line);
            EXPECT(row["embedding"].size() == tona::test::embed::kD);
            n++;
        }
        EXPECT(n == 2);
    }
    {
        std::ifstream idf(ids_path);
        std::string line;
        int n = 0;
        while (std::getline(idf, line)) {
            if (!line.empty()) n++;
        }
        EXPECT(n == 2);
    }
    // Missing required flags -> exit 2; unknown flag -> exit 2; missing input file -> exit 1
    EXPECT(run_proc(bin, {}) == 2);
    EXPECT(run_proc(bin, {model, "--unknown", "x"}) == 2);
    EXPECT(run_proc(bin, {model, "--in", (dir.path() / "missing.jsonl").string(), "--backend", "cpu"}) == 1);
}

#ifndef _WIN32
struct ChildGuard {
    pid_t pid = -1;
    int stop() {
        if (pid <= 0) return -1;
        kill(pid, SIGTERM);
        int status = 0;
        waitpid(pid, &status, 0);
        pid = -1;
        return status;
    }
    ~ChildGuard() { (void)stop(); }
    ChildGuard(const ChildGuard&) = delete;
    ChildGuard& operator=(const ChildGuard&) = delete;
    explicit ChildGuard(pid_t p) : pid(p) {}
};

void test_tona_server_embed_mode(const std::string& bin, const std::string& model) {
    const int port = tona::test::free_port();
    const std::string port_str = std::to_string(port);
    const pid_t child = fork();
    EXPECT(child >= 0);
    if (child == 0) {
        std::vector<char*> argv = {
            const_cast<char*>(bin.c_str()), const_cast<char*>(model.c_str()), const_cast<char*>("--host"),
            const_cast<char*>("127.0.0.1"), const_cast<char*>("--port"),      const_cast<char*>(port_str.c_str()),
            const_cast<char*>("--backend"), const_cast<char*>("cpu"),         nullptr};
        execv(bin.c_str(), argv.data());
        _exit(127);
    }
    ChildGuard child_guard(child);
    httplib::Client cli("127.0.0.1", port);
    bool ready = false;
    for (int i = 0; i < 400 && !ready; i++) {
        auto r = cli.Get("/status");
        if (r && r->status == 200 && json::parse(r->body).value("ready", false)) ready = true;
        if (!ready) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    EXPECT(ready);
    auto emb = cli.Post("/v1/embeddings", R"({"input":["hello","world"]})", "application/json");
    EXPECT(emb && emb->status == 200);
    if (emb && emb->status == 200) {
        const json body = json::parse(emb->body);
        EXPECT(body["data"].size() == 2 && body["data"][0]["embedding"].size() == tona::test::embed::kD);
    }
    const int status = child_guard.stop();
    EXPECT(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    // Invalid backend / drafter with embedding model -> non-zero exit (linger 0s)
    tona::test::set_env("TONA_ERROR_LINGER_S", "0");
    const std::string bad_port = std::to_string(tona::test::free_port());
    EXPECT(run_proc(bin, {model, "--host", "127.0.0.1", "--port", bad_port, "--backend", "hip"}) != 0);
    EXPECT(run_proc(bin,
                    {model, "--host", "127.0.0.1", "--port", bad_port, "--backend", "cpu", "--mtp", "fake.gguf"}) != 0);
}
#endif

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: test_embed_cli <tona-embed> <tona-server>\n");
        return 2;
    }
    const std::string embed_bin = argv[1];
    const std::string server_bin = argv[2];
    return tona::test::run("embed_cli", [&] {
        tona::test::TempDir dir("embed_cli");
        const std::string model = tona::test::embed::write_tiny_qwen3_embed(dir);
        test_tona_embed_cli(embed_bin, model, dir);
#ifndef _WIN32
        test_tona_server_embed_mode(server_bin, model);
#endif
    });
}
