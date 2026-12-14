// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for model_fetch resume recovery (HTTP 200/416 range rejection) and filesystem error handling.
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/catalog.h"
#include "core/model_fetch.h"
#include "testing/test_support.h"
#include "update/tests/update_testkit.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

in::CatalogEntry make_entry(const std::string& id, const std::string& body) {
    tona::update::Sha256 h;
    h.update(body.data(), body.size());
    const auto d = h.finish();
    in::CatalogEntry e;
    e.id = id, e.kind = "model", e.repo = "org/" + id, e.revision = std::string(40, 'b');
    e.files = {{"sub/" + id + ".gguf", body.size(), tona::update::to_hex(d.data(), d.size()), "", "", ""}};
    return e;
}

std::string entry_url(const in::CatalogEntry& e) {
    return "/" + e.repo + "/resolve/" + e.revision + "/" + e.files[0].path;
}

in::ModelSource loopback_source(const TestServer& s, int attempts = 2) {
    in::ModelSource src;
    src.base = "http://127.0.0.1:" + std::to_string(s.port());
    src.fetch.allow_http_loopback = true;
    src.fetch.connect_seconds = 3;
    src.fetch.read_seconds = 5;
    src.attempts = attempts;
    return src;
}

// Stale .part + server ignores Range (replies HTTP 200): attempt 1 removes .part, attempt 2 succeeds from byte 0.
void test_resume_recovers_from_http_200(const fs::path& dir) {
    std::string body(16384, 'm');
    for (size_t i = 0; i < body.size(); i++) body[i] = static_cast<char>('a' + i % 29);
    const in::CatalogEntry e = make_entry("no-range-200", body);
    TestServer srv;
    Route no_range(body);
    no_range.chunked = true;  // TestServer ignores Range and sends HTTP 200
    srv.set(entry_url(e), no_range);

    const fs::path models = dir / "m200";
    fs::create_directories(models / e.id);
    std::ofstream(models / e.id / (e.id + ".gguf.part"), std::ios::binary) << std::string(4096, 'Z');

    std::vector<std::string> lines;
    const std::string err = in::fetch_model(e, models.string(), loopback_source(srv, 2), "",
                                            [&](const std::string& l) { lines.push_back(l); });
    EXPECT(err.empty());
    EXPECT(read_file((models / e.id / (e.id + ".gguf")).string()) == body);
    EXPECT(!fs::exists(models / e.id / (e.id + ".gguf.part")));
    EXPECT(srv.hits(entry_url(e)) == 2);
}

// Stale .part + server rejects Range with HTTP 416: attempt 1 removes .part, attempt 2 succeeds from byte 0.
void test_resume_recovers_from_http_416(const fs::path& dir) {
    std::string body(12288, 'n');
    for (size_t i = 0; i < body.size(); i++) body[i] = static_cast<char>('A' + i % 23);
    const in::CatalogEntry e = make_entry("reject-416", body);
    TestServer srv;
    Route reject_416(body);
    reject_416.reject_range_416 = true;
    srv.set(entry_url(e), reject_416);

    const fs::path models = dir / "m416";
    fs::create_directories(models / e.id);
    std::ofstream(models / e.id / (e.id + ".gguf.part"), std::ios::binary) << std::string(2048, 'Y');

    const std::string err = in::fetch_model(e, models.string(), loopback_source(srv, 2), "", [](const std::string&) {});
    EXPECT(err.empty());
    EXPECT(read_file((models / e.id / (e.id + ".gguf")).string()) == body);
    EXPECT(!fs::exists(models / e.id / (e.id + ".gguf.part")));
    EXPECT(srv.hits(entry_url(e)) == 2);
}

#ifndef _WIN32
// Unreadable model directory returns an error string instead of throwing an uncaught filesystem_error.
void test_permission_error_does_not_throw(const fs::path& dir) {
    if (::geteuid() == 0) return;
    const std::string body(1024, 'p');
    const in::CatalogEntry e = make_entry("perm-err", body);
    TestServer srv;
    srv.set(entry_url(e), Route(body));

    const fs::path models = dir / "mperm";
    const fs::path mdir = models / e.id;
    fs::create_directories(mdir);
    EXPECT(::chmod(mdir.c_str(), 0000) == 0);
    std::string err;
    bool threw = false;
    try {
        err = in::fetch_model(e, models.string(), loopback_source(srv, 1), "", [](const std::string&) {});
    } catch (...) {
        threw = true;
    }
    ::chmod(mdir.c_str(), 0700);
    EXPECT(!threw);
    EXPECT(!err.empty());
}
#endif

void test_file_marked_verified_rejects_deep_and_oversized_mark(const fs::path& dir) {
    const std::string body(1024, 'v');
    const in::CatalogEntry e = make_entry("mark-safe", body);
    TestServer srv;
    srv.set(entry_url(e), Route(body));

    const fs::path models = dir / "mmark";
    EXPECT(in::fetch_model(e, models.string(), loopback_source(srv, 1), "", [](const std::string&) {}).empty());
    const fs::path model_path = models / e.id / (e.id + ".gguf");
    const fs::path mark_path = models / e.id / (e.id + ".gguf.sha256ok");
    EXPECT(in::file_marked_verified(model_path, e.files[0]));

    // Deeply nested JSON sidecar must be rejected safely without stack overflow
    {
        std::ofstream out(mark_path, std::ios::binary | std::ios::trunc);
        out << std::string(2000, '[') << std::string(2000, ']');
    }
    EXPECT(!in::file_marked_verified(model_path, e.files[0]));

    // Oversized (> 64 KiB) sidecar file must be rejected
    {
        std::ofstream out(mark_path, std::ios::binary | std::ios::trunc);
        out << std::string((size_t(64) << 10) + 64, ' ');
    }
    EXPECT(!in::file_marked_verified(model_path, e.files[0]));

    // Non-regular sidecar (directory) must be rejected
    fs::remove(mark_path);
    fs::create_directory(mark_path);
    EXPECT(!in::file_marked_verified(model_path, e.files[0]));
}

}  // namespace

int main() {
    return tona::test::guard("model_fetch", [&] {
        return run("model_fetch", [&] {
            TempDir dir("model-fetch");
            test_resume_recovers_from_http_200(dir.path());
            test_resume_recovers_from_http_416(dir.path());
#ifndef _WIN32
            test_permission_error_does_not_throw(dir.path());
#endif
            test_file_marked_verified_rejects_deep_and_oversized_mark(dir.path());
        });
    });
}
