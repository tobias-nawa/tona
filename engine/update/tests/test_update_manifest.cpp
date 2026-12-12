// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Manifest parsing of the updater: a valid manifest, and each way the schema, the paths, the limits or the context
// (platform, seq, expiry, trusted comment) can be violated.
#include <functional>
#include <string>

#include "testing/test_support.h"
#include "update/manifest.h"
#include "update/tests/update_testkit.h"

using namespace tona::test;
namespace {

// 2026-11-05T00:00:00Z
constexpr std::time_t kNow = 1793836800;

up::ManifestResult parse(const json& manifest, uint64_t last_seq = 0) {
    // The trusted comment a signer would have written; fields of the wrong type fall back to the valid ones
    const std::string version = manifest["version"].is_string() ? manifest["version"].get<std::string>() : "0.3.0";
    const uint64_t seq = manifest["seq"].is_number_unsigned() ? manifest["seq"].get<uint64_t>() : 3;
    up::ManifestContext ctx;
    ctx.now = kNow;
    ctx.last_seq = last_seq;
    return up::parse_manifest(manifest.dump(), comment_for(seq, version), ctx);
}

up::ManifestResult parse_with(const json& manifest, const up::ManifestContext& ctx) {
    return up::parse_manifest(manifest.dump(), comment_for(3, "0.3.0"), ctx);
}

json base() { return make_release("0.3.0", 3).manifest; }

// The manifest after `edit` must be rejected with a message containing `why`
void rejects(const std::string& label, const std::function<void(json&)>& edit, const std::string& why) {
    json m = base();
    edit(m);
    const auto r = parse(m);
    if (r.ok || !r.error.contains(why))
        std::fprintf(stderr, "case \"%s\": ok=%d error=\"%s\" (wanted \"%s\")\n", label.c_str(), r.ok, r.error.c_str(),
                     why.c_str());
    EXPECT(!r.ok);
    EXPECT(r.error.contains(why));
}

void path_of_first_file(json& m, const std::string& path) { m["files"][0]["path"] = path; }

void test_valid() {
    const auto r = parse(base());
    EXPECT(r.ok);
    EXPECT(r.manifest.version == "0.3.0");
    EXPECT(r.manifest.seq == 3);
    EXPECT(r.manifest.files.size() == 3);
    EXPECT(r.manifest.lock_id() == "888888888888");
    EXPECT(r.manifest.total_bytes() > 0);
    EXPECT(r.manifest.files[0].mode == 0755 || r.manifest.files[0].mode == 0644);
    EXPECT(!r.manifest.security);
}

void test_paths() {
    rejects("dotdot", [](json& m) { path_of_first_file(m, "bin/.."); }, "bad path");
    rejects("dotdot dir", [](json& m) { path_of_first_file(m, "../tona-server"); }, "bad path");
    rejects("dot", [](json& m) { path_of_first_file(m, "bin/."); }, "bad path");
    rejects("hidden", [](json& m) { path_of_first_file(m, "bin/.x"); }, "bad path");
    rejects("absolute", [](json& m) { path_of_first_file(m, "/bin/tona-server"); }, "two segments");
    rejects("three segments", [](json& m) { path_of_first_file(m, "bin/sub/tona-server"); }, "two segments");
    rejects("one segment", [](json& m) { path_of_first_file(m, "tona-server"); }, "two segments");
    rejects("other area", [](json& m) { path_of_first_file(m, "etc/tona-server"); }, "bad path");
    rejects("space", [](json& m) { path_of_first_file(m, "bin/tona server"); }, "bad path");
    rejects("semicolon", [](json& m) { path_of_first_file(m, "bin/a;b"); }, "bad path");
    rejects("backslash", [](json& m) { path_of_first_file(m, "bin/a\\b"); }, "bad path");
    rejects("non-ascii", [](json& m) { path_of_first_file(m, "bin/\xc3\xa4"); }, "bad path");
    rejects("empty name", [](json& m) { path_of_first_file(m, "bin/"); }, "bad path");
    rejects("long name", [](json& m) { path_of_first_file(m, "bin/" + std::string(101, 'a')); }, "bad path");
    rejects("duplicate path", [](json& m) { m["files"][1]["path"] = m["files"][0]["path"]; }, "duplicate path");
    rejects("duplicate asset", [](json& m) { m["files"][1]["asset"] = m["files"][0]["asset"]; }, "duplicate asset");
    rejects("asset with slash", [](json& m) { m["files"][0]["asset"] = "a/b"; }, "asset name");
    rejects(
        "no server",
        [](json& m) {
            m["files"][0]["path"] = "bin/other";
            m["files"][1]["path"] = "bin/other2";
        },
        std::string(up::kServerPath) + " is missing");
}

void test_platforms() {
    for (const std::string& bad :
         {std::string(""), std::string("../evil"), std::string("UPPER"), std::string("-lead"), std::string("trail-"),
          std::string("_lead"), std::string("trail_"), std::string("has space"), std::string(49, 'a')})
        rejects("bad platform " + bad, [&](json& m) { m["files"][0]["platform"] = bad; }, "invalid platform");
    rejects("platform number", [](json& m) { m["files"][0]["platform"] = 1; }, "not a string");
    rejects("missing platform", [](json& m) { m["files"][0].erase("platform"); }, "missing key");
    rejects(
        "any and single platform share a path",
        [](json& m) {
            m["files"][3]["platform"] = "any";
            m["files"][3]["path"] = std::string(up::kServerPath);
        },
        "both for any platform");
    rejects(
        "duplicate path on one platform",
        [](json& m) {
            m["files"][3]["platform"] = m["files"][1]["platform"];
            m["files"][3]["path"] = m["files"][1]["path"];
        },
        "duplicate path");
    // A client sees the files of its own platform only; the build's own platform always has a server
    up::ManifestContext ctx;
    ctx.now = kNow;
    const auto own = up::parse_manifest(base().dump(), comment_for(3, "0.3.0"), ctx);
    EXPECT(own.ok);
    for (const auto& f : own.manifest.files) EXPECT(f.platform == up::kPlatform || f.platform == "any");
    // The other platform's file is the one with the server: that client sees exactly it
    ctx.platform = up::kPlatform == up::kPlatformLinux ? "macos-arm64" : "linux-x86_64-hip";
    const auto other = up::parse_manifest(base().dump(), comment_for(3, "0.3.0"), ctx);
    EXPECT(other.ok);
    EXPECT(other.manifest.files.size() == 1 && other.manifest.files[0].asset == "other-platform-tona-server");
    ctx.platform = "linux-x86_64-vulkan";
    EXPECT(parse_with(base(), ctx).error.contains("bin/tona-server is missing"));  // a Linux-style platform
}

void test_file_fields() {
    rejects("mode 4755", [](json& m) { m["files"][0]["mode"] = "4755"; }, "mode");
    rejects("mode 0777", [](json& m) { m["files"][0]["mode"] = "0777"; }, "mode");
    rejects("mode number", [](json& m) { m["files"][0]["mode"] = 755; }, "not a string");
    rejects("size zero", [](json& m) { m["files"][0]["size"] = 0; }, "out of range");
    rejects("size over limit", [](json& m) { m["files"][0]["size"] = (5ull << 30); }, "out of range");
    rejects(
        "total over limit",
        [](json& m) {
            m["files"][0]["size"] = (3ull << 30);
            m["files"][1]["size"] = (3ull << 30);
        },
        "total size");
    rejects("negative size", [](json& m) { m["files"][0]["size"] = -1; }, "non-negative");
    rejects("float size", [](json& m) { m["files"][0]["size"] = 1.5; }, "non-negative");
    rejects("hash upper case", [](json& m) { m["files"][0]["sha256"] = std::string(64, 'A'); }, "sha256");
    rejects("hash short", [](json& m) { m["files"][0]["sha256"] = "ab"; }, "sha256");
    rejects("missing file key", [](json& m) { m["files"][0].erase("mode"); }, "missing key");
    rejects("no files", [](json& m) { m["files"] = json::array(); }, "1 to 1024");
    rejects("files not array", [](json& m) { m["files"] = "x"; }, "1 to 1024");
    rejects(
        "too many files",
        [](json& m) {
            for (int i = 0; i < 300; i++)
                m["files"].push_back({{"asset", "a" + std::to_string(i)},
                                      {"path", "bin/a" + std::to_string(i)},
                                      {"platform", "any"},
                                      {"size", 1},
                                      {"sha256", std::string(64, 'a')},
                                      {"mode", "0644"}});
        },
        "max 256");
}

void test_top_level_fields() {
    rejects("missing key", [](json& m) { m.erase("commit"); }, "missing key");
    rejects("schema 2", [](json& m) { m["schema"] = 2; }, "schema");
    rejects("schema string", [](json& m) { m["schema"] = "1"; }, "schema");
    rejects("product", [](json& m) { m["product"] = "other"; }, "product");
    rejects(
        "too many keys",
        [](json& m) {
            for (int i = 0; i < 70; i++) m["ext_" + std::to_string(i)] = i;
        },
        "too many keys");
    rejects("version with slash", [](json& m) { m["version"] = "../1.0.0"; }, "version");
    rejects("version two parts", [](json& m) { m["version"] = "1.0"; }, "version");
    rejects("version suffix", [](json& m) { m["version"] = "1.0.0-rc1"; }, "version");
    rejects("version rc zero", [](json& m) { m["version"] = "1.0.0-rc.0"; }, "version");
    rejects("version beta suffix", [](json& m) { m["version"] = "1.0.0-beta.1"; }, "version");
    rejects("version empty part", [](json& m) { m["version"] = "1..0"; }, "version");
    json rc = base();
    rc["version"] = "1.1.0-rc.1";
    EXPECT(parse(rc).ok && parse(rc).manifest.version == "1.1.0-rc.1");
    rejects("seq zero", [](json& m) { m["seq"] = 0; }, "out of range");
    rejects("seq huge", [](json& m) { m["seq"] = (1ull << 60); }, "out of range");
    rejects("seq string", [](json& m) { m["seq"] = "3"; }, "non-negative");
    rejects("commit short", [](json& m) { m["commit"] = "abc"; }, "commit");
    rejects(
        "lock upper", [](json& m) { m["runtime_locks"][std::string(up::kPlatform)] = std::string(64, 'F'); },
        "runtime_locks");
    rejects("lock not object", [](json& m) { m["runtime_locks"] = "bad"; }, "runtime_locks");
    rejects("lock bad plat", [](json& m) { m["runtime_locks"]["../evil"] = std::string(64, 'a'); }, "invalid platform");
    rejects("lock any plat", [](json& m) { m["runtime_locks"]["any"] = std::string(64, 'a'); }, "invalid platform");
    rejects("severity", [](json& m) { m["severity"] = "critical"; }, "severity");
    rejects("changelog escape", [](json& m) { m["changelog"] = "x\x1b[31mred"; }, "control character");
    rejects("changelog huge", [](json& m) { m["changelog"] = std::string(17000, 'x'); }, "too long");
    rejects("released bad", [](json& m) { m["released"] = "2026-02-30T00:00:00Z"; }, "UTC time");
    rejects("expires zone", [](json& m) { m["expires"] = "2027-05-02T00:00:00+01:00"; }, "UTC time");
    rejects("released after expires", [](json& m) { m["released"] = "2028-01-01T00:00:00Z"; }, "after it expires");
}

void test_freshness_and_context() {
    EXPECT(!parse(base(), 4).ok);  // rollback
    EXPECT(parse(base(), 4).error.contains("older"));
    EXPECT(parse(base(), 3).ok);  // same seq is parsed; the caller reports "up to date"
    json expired = base();
    expired["expires"] = "2026-11-04T00:00:00Z";
    EXPECT(parse(expired).error.contains("expired"));
    up::ManifestContext ctx;
    ctx.now = kNow;
    const std::string text = base().dump();
    EXPECT(!up::parse_manifest(text, comment_for(4, "0.3.0"), ctx).ok);  // trusted comment of another seq
    EXPECT(!up::parse_manifest(text, comment_for(3, "0.3.1"), ctx).ok);
    EXPECT(!up::parse_manifest(text, "", ctx).ok);
    EXPECT(up::parse_manifest(text, comment_for(3, "0.3.0") + " ", ctx).error.contains("trusted comment"));
    json security = base();
    security["severity"] = "security";
    EXPECT(parse(security).manifest.security);
}

void test_json_strictness() {
    up::ManifestContext ctx;
    ctx.now = kNow;
    const std::string good = base().dump();
    const std::string comment = comment_for(3, "0.3.0");
    const auto bad = [&](const std::string& text, const std::string& why) {
        const auto r = up::parse_manifest(text, comment, ctx);
        EXPECT(!r.ok);
        EXPECT(r.error.contains(why));
    };
    // The same key twice: nlohmann alone would keep the last one silently
    std::string dup = good;
    dup.insert(1, "\"seq\":2,");
    bad(dup, "duplicate key");
    std::string dup_nested = good;
    dup_nested.insert(dup_nested.find("\"asset\""), R"("asset":"x",)");
    bad(dup_nested, "duplicate key");
    bad(good + "x", "not valid JSON");
    bad(good + " {}", "not valid JSON");
    bad("[]", "not an object");
    bad("", "not valid JSON");
    bad("{\"a\":" + std::string(50, '[') + std::string(50, ']') + "}", "nests too deeply");
    bad(std::string(2 << 20, ' '), "larger than 1 MiB");
    std::string bad_utf8 = good;
    bad_utf8.replace(bad_utf8.find("Test"), 4, "\xff\xfe\xfd\xfc");
    bad(bad_utf8, "not valid JSON");
}

void test_time_parser() {
    std::time_t t = 0;
    EXPECT(up::parse_utc_time("2027-05-02T00:00:00Z", t));
    EXPECT(t == 1809216000);
    EXPECT(up::parse_utc_time("2024-02-29T23:59:59Z", t));
    for (const char* s :
         {"", "2027-05-02T00:00:00", "2027-05-02 00:00:00Z", "2027-13-02T00:00:00Z", "2027-02-29T00:00:00Z",
          "2027-05-02T24:00:00Z", " 027-05-02T00:00:00Z", "+027-05-02T00:00:00Z", "2027-05-02T00:00:00z",
          "2027-05-02T00:00:00ZZ", "2027-5-02T000:00:00Z", "1969-12-31T23:59:59Z"}) {
        const std::time_t before = t;
        EXPECT(!up::parse_utc_time(s, t) && t == before);
    }
}

// A release for three platforms; the Windows files are .exe programs without DLLs (the C runtime is linked in)
json file_entry(const std::string& asset, const std::string& path, const std::string& platform, char hash = 'a') {
    return {{"asset", asset},
            {"path", path},
            {"platform", platform},
            {"size", 100},
            {"sha256", std::string(64, hash)},
            {"mode", path.ends_with(".exe") ? "0755" : "0644"}};
}

json four_platform_manifest() {
    json m = base();
    m["files"] = json::array({file_entry("linux-tona-server", "bin/tona-server", "linux-x86_64-hip"),
                              file_entry("linux-cuda-tona-server", "bin/tona-server", "linux-x86_64-cuda"),
                              file_entry("linux-cuda-tona", "bin/tona", "linux-x86_64-cuda"),
                              file_entry("linux-cuda-LICENSES.txt", "bin/tona-LICENSES.txt", "linux-x86_64-cuda"),
                              file_entry("macos-tona-server", "bin/tona-server", "macos-arm64"),
                              file_entry("win-tona-server.exe", "bin/tona-server.exe", "windows-x86_64-cuda"),
                              file_entry("win-tona.exe", "bin/tona.exe", "windows-x86_64-cuda"),
                              file_entry("win-LICENSES.txt", "bin/tona-LICENSES.txt", "windows-x86_64-cuda")});
    return m;
}

up::ManifestResult parse_for(const json& m, const std::string& platform) {
    up::ManifestContext ctx;
    ctx.now = kNow;
    ctx.platform = platform;
    return parse_with(m, ctx);
}

void test_windows_platform() {
    const std::string win = "windows-x86_64-cuda";
    EXPECT(up::kPlatformWindows == "windows-x86_64");
    EXPECT(up::kPlatformWindowsCuda == win);
    EXPECT(up::kPlatformWindowsHip == "windows-x86_64-hip");
    EXPECT(up::is_windows_platform(up::kPlatformWindowsHip) && up::is_known_platform(up::kPlatformWindowsHip));
    const auto r = parse_for(four_platform_manifest(), win);
    EXPECT(r.ok);
    EXPECT(r.manifest.files.size() == 3 && !r.manifest.has_runtime());
    for (const auto& f : r.manifest.files) EXPECT(f.platform == win);
    // The other platforms see no Windows file, and a same path on two platforms is fine
    const auto linux_view = parse_for(four_platform_manifest(), "linux-x86_64-hip");
    EXPECT(linux_view.ok && linux_view.manifest.files.size() == 1);
    // The Windows server is bin/tona-server.exe: the Unix name does not count
    json no_exe = four_platform_manifest();
    no_exe["files"][5]["path"] = "bin/tona-server";
    const auto missing = parse_for(no_exe, win);
    EXPECT(!missing.ok && missing.error.contains("bin/tona-server.exe is missing for windows-x86_64-cuda"));
    // Paths are unique per platform, and a file for any platform cannot share a path with a Windows file
    json twice = four_platform_manifest();
    twice["files"][7]["path"] = "bin/tona.exe";
    const auto dup = parse_for(twice, win);
    EXPECT(!dup.ok && dup.error.contains("duplicate path bin/tona.exe for windows-x86_64-cuda"));
    json any = four_platform_manifest();
    any["files"].push_back(file_entry("shared-tona.exe", "bin/tona.exe", "any", 'b'));
    const auto both = parse_for(any, win);
    EXPECT(!both.ok && both.error.contains("both for any platform"));
    EXPECT(up::server_path_for("linux-x86_64-hip") == "bin/tona-server");
}

void test_linux_cuda_platform() {
    const std::string lc = "linux-x86_64-cuda";
    EXPECT(up::kPlatformLinuxCuda == lc);
    EXPECT(up::server_path_for(lc) == "bin/tona-server");
    const auto r = parse_for(four_platform_manifest(), lc);
    EXPECT(r.ok);
    EXPECT(r.manifest.files.size() == 3 && !r.manifest.has_runtime());
    for (const auto& f : r.manifest.files) EXPECT(f.platform == lc);
    // Missing server is rejected
    json no_srv = four_platform_manifest();
    no_srv["files"][1]["path"] = "bin/other";
    const auto missing = parse_for(no_srv, lc);
    EXPECT(!missing.ok && missing.error.contains("bin/tona-server is missing for linux-x86_64-cuda"));
    // Duplicate path on linux-x86_64-cuda is rejected
    json twice = four_platform_manifest();
    twice["files"][3]["path"] = "bin/tona";
    const auto dup = parse_for(twice, lc);
    EXPECT(!dup.ok && dup.error.contains("duplicate path bin/tona for linux-x86_64-cuda"));
}

// scripts/release_manifest.py wrote this file (tools/tests/test_release_manifest.py checks it is current)
void test_manifest_written_by_the_release_script(const std::string& data_dir) {
    up::ManifestContext ctx;
    ctx.now = kNow;
    ctx.platform = "linux-x86_64-hip";
    const std::string text = read_file(data_dir + "/created-manifest.json");
    const auto r = up::parse_manifest(text, comment_for(3, "0.3.0"), ctx);
    if (!r.ok) std::fprintf(stderr, "%s\n", r.error.c_str());
    EXPECT(r.ok);
    EXPECT(r.manifest.files.size() == 3);
    EXPECT(r.manifest.lock_id() == "888888888888");
    EXPECT(r.manifest.changelog == "Test release.");
    EXPECT(r.manifest.expires > r.manifest.released);
    // The same file read by a Mac: its own three files, no runtime
    ctx.platform = "macos-arm64";
    const auto mac = up::parse_manifest(text, comment_for(3, "0.3.0"), ctx);
    EXPECT(mac.ok);
    EXPECT(mac.manifest.files.size() == 3 && !mac.manifest.has_runtime());
}

// All Windows releases (CPU, CUDA, HIP) name their server with the extension and coexist in one manifest
void test_windows_cpu_and_cuda_coexist() {
    const auto windows_manifest = [](const std::string& platform, const std::string& server_path) {
        json m = base();
        m["files"] = json::array({file_entry("win-server", server_path, platform, 'e')});
        return m;
    };
    for (const std::string_view p : {up::kPlatformWindows, up::kPlatformWindowsCuda, up::kPlatformWindowsHip}) {
        up::ManifestContext ctx;
        ctx.now = kNow;
        ctx.platform = std::string(p);
        EXPECT(parse_with(windows_manifest(ctx.platform, "bin/tona-server.exe"), ctx).ok);
        EXPECT(parse_with(windows_manifest(ctx.platform, "bin/tona-server"), ctx)
                   .error.contains("bin/tona-server.exe is missing"));
        EXPECT(up::server_path_for(p) == "bin/tona-server.exe");
    }
    // All three Windows platforms in one manifest: each client gets only its own server
    json all_win = base();
    all_win["files"] =
        json::array({file_entry("win-cpu-server", "bin/tona-server.exe", std::string(up::kPlatformWindows), 'e'),
                     file_entry("win-cuda-server", "bin/tona-server.exe", std::string(up::kPlatformWindowsCuda), 'f'),
                     file_entry("win-hip-server", "bin/tona-server.exe", std::string(up::kPlatformWindowsHip), 'd')});
    for (const auto& [plat, asset] :
         std::vector<std::pair<std::string_view, std::string>>{{up::kPlatformWindows, "win-cpu-server"},
                                                               {up::kPlatformWindowsCuda, "win-cuda-server"},
                                                               {up::kPlatformWindowsHip, "win-hip-server"}}) {
        const auto r = parse_for(all_win, std::string(plat));
        EXPECT(r.ok && r.manifest.files.size() == 1 && r.manifest.files[0].asset == asset && !r.manifest.has_runtime());
    }
    EXPECT(up::server_path_for("linux-x86_64-hip") == "bin/tona-server");
}

void test_runtime_locks_and_legacy_fallback() {
    // Without runtime files (macOS, Windows CUDA/HIP, Linux CUDA): runtime_locks is optional
    json m = four_platform_manifest();
    m["files"].push_back(file_entry("win-hip-server.exe", "bin/tona-server.exe", "windows-x86_64-hip", 'c'));
    m.erase("runtime_locks");
    for (const char* plat : {"macos-arm64", "windows-x86_64-cuda", "windows-x86_64-hip", "linux-x86_64-cuda"}) {
        const auto r = parse_for(m, plat);
        EXPECT(r.ok && !r.manifest.has_runtime() && r.manifest.runtime_lock_sha256.empty());
    }
    // With runtime files: missing runtime_locks entry for this platform is rejected
    json with_rt = base();
    with_rt.erase("runtime_locks");
    const auto bad_rt = parse(with_rt);
    EXPECT(!bad_rt.ok && bad_rt.error.contains("runtime_locks"));
    // Legacy rocm_lock_sha256 fallback works for linux-x86_64-hip; invalid or conflicting values are rejected
    json legacy = base();
    legacy.erase("runtime_locks");
    legacy["rocm_lock_sha256"] = std::string(64, '7');
    if (up::kPlatform == up::kPlatformLinux) {
        const auto ok = parse(legacy);
        EXPECT(ok.ok && ok.manifest.lock_id() == "777777777777");
    }
    legacy["runtime_locks"] = {{"linux-x86_64-hip", std::string(64, '8')}};
    EXPECT(!parse_for(legacy, "macos-arm64").ok);
    json bad_hex = four_platform_manifest();
    bad_hex["rocm_lock_sha256"] = "not-a-hash";
    EXPECT(!parse_for(bad_hex, "macos-arm64").ok);
}

void test_forward_compat_v1_1_manifest() {
    // A v1.0.0 client must accept a v1.1 manifest with brand-new platforms and optional metadata fields
    json m = base();
    m["min_client_version"] = "1.1.0";
    m["ext"] = {{"rollout_pct", 50}, {"channel", "stable"}};
    m["files"][0]["compression"] = "zstd";
    m["runtime_locks"]["linux-x86_64-vulkan"] = std::string(64, '9');
    m["files"].push_back(file_entry("vk-server", "bin/tona-server", "linux-x86_64-vulkan", '1'));
    m["files"].push_back(file_entry("vk-rt", "runtime/libvk.so", "linux-x86_64-vulkan", '2'));
    m["files"].push_back(file_entry("arm-server", "bin/tona-server", "linux-arm64", '3'));
    m["files"].push_back(file_entry("win-arm-server.exe", "bin/tona-server.exe", "windows-arm64", '4'));
    EXPECT(parse(m).ok);
    const auto vk = parse_for(m, "linux-x86_64-vulkan");
    EXPECT(vk.ok && vk.manifest.has_runtime() && vk.manifest.lock_id() == "999999999999");
    EXPECT(parse_for(m, "linux-arm64").ok);
    EXPECT(parse_for(m, "windows-arm64").ok);
    // Duplicate unknown keys, invalid foreign platform slugs, and bad SHA-256 hashes are still rejected
    std::string dup_opt = m.dump();
    dup_opt.insert(1, R"("min_client_version":"1.0.0",)");
    up::ManifestContext ctx;
    ctx.now = kNow;
    EXPECT(!up::parse_manifest(dup_opt, comment_for(3, "0.3.0"), ctx).ok);
    json bad_slug = m;
    bad_slug["files"].back()["platform"] = "../evil";
    EXPECT(!parse(bad_slug).ok);
    json bad_upper = m;
    bad_upper["files"].back()["platform"] = "UPPER";
    EXPECT(!parse(bad_upper).ok);
    json bad_sha = m;
    bad_sha["files"].back()["sha256"] = "not-a-sha256";
    EXPECT(!parse(bad_sha).ok);
}

void test_per_platform_limits() {
    json multi = base();
    multi["files"] = json::array();
    for (const char* p : {"linux-x86_64-hip", "linux-x86_64-cuda", "macos-arm64", "windows-x86_64",
                          "windows-x86_64-cuda", "windows-x86_64-hip"}) {
        json e = file_entry(std::string(p) + "-srv", up::server_path_for(p), p);
        e["size"] = 1ull << 30;
        multi["files"].push_back(std::move(e));
    }
    EXPECT(parse(multi).ok);
    json over = multi;
    over["files"].push_back(file_entry("extra-big", "bin/extra", std::string(up::kPlatform)));
    over["files"].back()["size"] = (3ull << 30) + 1;
    EXPECT(!parse(over).ok && parse(over).error.contains("total size"));
}

}  // namespace

int main(int argc, char** argv) {
    return tona::test::guard("update_manifest", [&] {
        if (argc < 2) return 2;
        const std::string data_dir = argv[1];
        return run("update_manifest", [&data_dir] {
            test_valid();
            test_paths();
            test_platforms();
            test_windows_platform();
            test_windows_cpu_and_cuda_coexist();
            test_linux_cuda_platform();
            test_runtime_locks_and_legacy_fallback();
            test_forward_compat_v1_1_manifest();
            test_per_platform_limits();
            test_file_fields();
            test_top_level_fields();
            test_freshness_and_context();
            test_json_strictness();
            test_time_parser();
            test_manifest_written_by_the_release_script(data_dir);
        });
    });
}
