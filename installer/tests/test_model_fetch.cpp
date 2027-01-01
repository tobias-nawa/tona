// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for model_fetch resume recovery (HTTP 200/416 range rejection) and filesystem error handling.
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/catalog.h"
#include "core/release/model_fetch.h"
#include "core/release/release_steps.h"
#include "core/space.h"
#include "sized_file.h"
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

// The log has one line per 10 % of a download, the first and the last included: it stays readable, and the early
// steps of the install are still on the screen after the download
void test_download_logs_a_line_per_ten_percent(const fs::path& dir) {
    std::string body(2'000'000, 'p');
    for (size_t i = 0; i < body.size(); i++) body[i] = static_cast<char>('a' + i % 23);
    const in::CatalogEntry e = make_entry("log-step", body);
    TestServer srv;
    srv.set(entry_url(e), Route(body));
    std::vector<std::string> lines;
    const std::string err = in::fetch_model(e, (dir / "mlog").string(), loopback_source(srv, 1), "",
                                            [&](const std::string& l) { lines.push_back(l); });
    EXPECT(err.empty());
    const auto steps =
        std::count_if(lines.begin(), lines.end(), [](const std::string& l) { return l.contains(" / "); });
    EXPECT(steps >= 2 && steps <= 11);
    const auto last =
        std::find_if(lines.rbegin(), lines.rend(), [](const std::string& l) { return l.contains(" / "); });
    EXPECT(last != lines.rend());
    if (last != lines.rend()) {  // the last line says "done / total" with both equal
        const size_t slash = last->find(" / ");
        const size_t colon = last->rfind(": ", slash);
        EXPECT(last->substr(colon + 2, slash - colon - 2) == last->substr(slash + 3));
    }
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

// The kind of failure the fetch reports, per cause: the failed-download page orders its choices by it
void test_failure_kinds(const fs::path& dir) {
    const std::string body(2048, 'k');
    const in::CatalogEntry e = make_entry("kinds", body);
    const auto kind_of = [&](const std::string& name, const in::ModelSource& src) {
        return in::fetch_model_outcome(e, (dir / name).string(), src, "", [](const std::string&) {}).kind;
    };
    {
        TestServer srv;
        Route gated(body);
        gated.status = 403;
        srv.set(entry_url(e), gated);
        EXPECT(kind_of("kgated", loopback_source(srv, 3)) == in::FailureKind::Gated);
        EXPECT(srv.hits(entry_url(e)) == 1);  // never retried
    }
    {
        TestServer srv;
        srv.set(entry_url(e), Route(std::string(body.size(), 'x')));
        EXPECT(kind_of("khash", loopback_source(srv)) == in::FailureKind::HashMismatch);
    }
    {
        TestServer srv;
        Route missing(body);
        missing.status = 404;
        srv.set(entry_url(e), missing);
        EXPECT(kind_of("k404", loopback_source(srv, 1)) == in::FailureKind::Other);
        Route busy(body);
        busy.status = 503;
        srv.set(entry_url(e), busy);
        EXPECT(kind_of("k503", loopback_source(srv, 1)) == in::FailureKind::Network);
    }
    {
        in::ModelSource down = loopback_source(TestServer(), 1);  // the server is gone when the fetch runs
        EXPECT(kind_of("kdown", down) == in::FailureKind::Network);
        // the page gets a sentence of ours, the library's words stay in the error text for the log
        const in::FetchOutcome r = in::fetch_model_outcome(e, (dir / "kdown2").string(), down, "", [](auto&) {});
        EXPECT(r.plain == "The connection broke off during the download.");
        EXPECT(r.error.contains("request failed") && !r.plain.contains("request failed"));
    }
    {
        TestServer srv;
        Route busy(body);
        busy.status = 503;
        srv.set(entry_url(e), busy);
        const in::FetchOutcome r =
            in::fetch_model_outcome(e, (dir / "k503b").string(), loopback_source(srv, 1), "", [](auto&) {});
        EXPECT(r.plain == "The download server answered HTTP 503 and the download stopped.");
    }
    {
        TestServer srv;
        srv.set(entry_url(e), Route(std::string(body.size(), 'x')));
        const in::FetchOutcome r =
            in::fetch_model_outcome(e, (dir / "khashb").string(), loopback_source(srv), "", [](auto&) {});
        EXPECT(r.plain == "The file does not match the published checksum.");
    }
    {
        TestServer srv;
        srv.set(entry_url(e), Route(body));
        in::ModelSource full = loopback_source(srv);
        full.free_bytes = [](const fs::path&) { return int64_t{1000}; };
        EXPECT(kind_of("kfull", full) == in::FailureKind::DiskFull);
        EXPECT(srv.hits(entry_url(e)) == 0);  // nothing is requested for a drive that cannot hold it
        const in::FetchOutcome r = in::fetch_model_outcome(e, (dir / "kfull2").string(), full, "", [](auto&) {});
        EXPECT(r.plain.starts_with("Not enough free space in ") &&
               r.plain.contains("0.0 GB needed, and 5.0 GB must stay free"));
    }
    EXPECT(in::failure_of_errno(ENOSPC) == in::FailureKind::DiskFull);
    EXPECT(in::failure_of_errno(EACCES) == in::FailureKind::NoPermission);
    EXPECT(in::failure_of_errno(EROFS) == in::FailureKind::NoPermission);
    EXPECT(in::failure_of_errno(EIO) == in::FailureKind::Other);
}

#ifndef _WIN32
// A write that fails on the way (the part file is the full-drive device) is a full drive, not "something else"
void test_write_failure_is_disk_full(const fs::path& dir) {
    std::error_code ec;
    if (!fs::exists("/dev/full", ec)) return;
    const std::string body(2048, 'f');
    const in::CatalogEntry e = make_entry("devfull", body);
    TestServer srv;
    srv.set(entry_url(e), Route(body));
    const fs::path models = dir / "mfull";
    fs::create_directories(models / e.id);
    fs::create_symlink("/dev/full", models / e.id / (e.id + ".gguf.part"), ec);
    const in::FetchOutcome r =
        in::fetch_model_outcome(e, models.string(), loopback_source(srv, 1), "", [](const std::string&) {});
    EXPECT(r.kind == in::FailureKind::DiskFull);
    EXPECT(r.error.contains("cannot write"));
}

// A folder that cannot be written is a permission problem
void test_unwritable_folder_is_no_permission(const fs::path& dir) {
    if (::geteuid() == 0) return;
    const std::string body(1024, 'u');
    const in::CatalogEntry e = make_entry("noperm", body);
    TestServer srv;
    srv.set(entry_url(e), Route(body));
    const fs::path models = dir / "mnoperm";
    fs::create_directories(models / e.id);
    EXPECT(::chmod((models / e.id).c_str(), 0500) == 0);
    const in::FetchOutcome r =
        in::fetch_model_outcome(e, models.string(), loopback_source(srv, 1), "", [](const std::string&) {});
    ::chmod((models / e.id).c_str(), 0700);
    EXPECT(r.kind == in::FailureKind::NoPermission);
}
#endif

// Only downloaded bytes count: a partial file and a finished file, not the licence text next to them
void test_bytes_on_disk(const fs::path& dir) {
    const std::string body(4096, 'd');
    const in::CatalogEntry e = make_entry("ondisk", body);
    const fs::path models = dir / "mdisk";
    EXPECT(in::bytes_on_disk(e, models.string()) == 0);
    fs::create_directories(models / e.id);
    std::ofstream(models / e.id / "TONA-LICENCE.txt") << "terms";
    EXPECT(in::bytes_on_disk(e, models.string()) == 0);
    std::ofstream(models / e.id / (e.id + ".gguf.part"), std::ios::binary) << std::string(1000, 'x');
    EXPECT(in::bytes_on_disk(e, models.string()) == 1000);
}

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

// A file of several GB takes minutes to hash: the log shows its progress, a line per 10%. A sparse file of 1 GB
// stands in (its bytes are zeros and cost no disk).
void test_hashing_a_large_file_shows_progress(const fs::path& dir) {
    constexpr uint64_t kSize = 1000ULL * 1000 * 1000;
    const std::string chunk(1 << 20, '\0');
    tona::update::Sha256 h;
    for (uint64_t left = kSize; left > 0;) {
        const uint64_t n = std::min<uint64_t>(left, chunk.size());
        h.update(chunk.data(), n);
        left -= n;
    }
    const auto d = h.finish();
    in::CatalogEntry e;
    e.id = "big", e.kind = "model", e.repo = "org/big", e.revision = std::string(40, 'c');
    e.files = {{"big.gguf", kSize, tona::update::to_hex(d.data(), d.size()), "", "", ""}};
    const fs::path models = dir / "mbig";
    fs::create_directories(models / e.id);
    tona::test::make_sized_file(models / e.id / "big.gguf", kSize);
    std::vector<std::string> lines;
    const std::string err =
        in::fetch_model(e, models.string(), in::ModelSource{}, "", [&](const std::string& l) { lines.push_back(l); });
    EXPECT(err.empty());
    int progress = 0;
    for (const std::string& l : lines) progress += l.contains("0% of ") && l.contains("hashed");
    EXPECT(progress == 9);  // 10% to 90%; the end is the line "ok"
}

// Companion mmproj entries for Ornith, Coder and Qwen4 land inside <models_dir>/<model_id>/ and queue in setup plans
void test_companion_mmproj_dir_and_plan(const fs::path& dir) {
    const std::string models = (dir / "mmproj-models").string();
    for (const auto& [mid, vid] :
         std::vector<std::pair<std::string, std::string>>{{"coder-iq1_m", "coder-iq1_m-mmproj"},
                                                          {"ornith-1.5-35b-a3b", "ornith-1.5-35b-a3b-mmproj"},
                                                          {"qwen4-35b-a3b", "qwen4-35b-a3b-mmproj"}}) {
        EXPECT(in::mmproj_entry_id(mid) == vid);
        const in::CatalogEntry* m = in::find_entry(mid);
        const in::CatalogEntry* v = in::find_entry(vid);
        EXPECT(m && v && v->kind == "mmproj" && in::pinned(*v));
        EXPECT(in::model_dir(models, *v) == in::model_dir(models, *m));
        EXPECT(in::model_bytes(mid) >= in::entry_bytes(mid) + in::entry_bytes(vid));
    }
    in::Settings s;
    s.model = "ornith-1.5-35b-a3b";
    in::Target t = in::release_target((dir / "mmproj-root").string());
    t.models_dir = models;
    const auto steps = in::plan_release_steps({}, s, t, {});
    const auto has_step = [&](const std::string& needle, bool& done) {
        for (const in::Step& st : steps)
            if (st.title.contains(needle)) return done = st.done, true;
        return false;
    };
    bool model_done = true, mmproj_done = true;
    EXPECT(has_step("ornith-1.5-35b-a3b (SHA-256)", model_done) && !model_done);
    EXPECT(has_step("ornith-1.5-35b-a3b-mmproj (SHA-256)", mmproj_done) && !mmproj_done);
    // Size split counts the companion mmproj inside the parent model's folder
    const in::CatalogEntry* om = in::find_entry("ornith-1.5-35b-a3b");
    const in::CatalogEntry* ov = in::find_entry("ornith-1.5-35b-a3b-mmproj");
    fs::create_directories(in::model_dir(models, *om));
    tona::test::make_sized_file(in::model_dir(models, *om) / om->files[0].name(), om->files[0].size);
    const in::LoadSplit missing_vp = in::model_split("ornith-1.5-35b-a3b", models);
    EXPECT(missing_vp.here == om->files[0].size && missing_vp.download == ov->files[0].size);
    tona::test::make_sized_file(in::model_dir(models, *ov) / ov->files[0].name(), ov->files[0].size);
    const in::LoadSplit complete = in::model_split("ornith-1.5-35b-a3b", models);
    EXPECT(complete.download == 0 && complete.here == om->files[0].size + ov->files[0].size);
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
            test_write_failure_is_disk_full(dir.path());
            test_unwritable_folder_is_no_permission(dir.path());
#endif
            test_failure_kinds(dir.path());
            test_bytes_on_disk(dir.path());
            test_download_logs_a_line_per_ten_percent(dir.path());
            test_file_marked_verified_rejects_deep_and_oversized_mark(dir.path());
            test_hashing_a_large_file_shows_progress(dir.path());
            test_companion_mmproj_dir_and_plan(dir.path());
        });
    });
}
