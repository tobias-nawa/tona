// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The signed release manifest (schema 1). Parsed only after the signature check; duplicate keys, wrong types on known
// fields, bad paths, invalid platform slugs, or sizes beyond the limits are errors. Bounded unknown optional keys and
// foreign platform slugs are accepted for forward compatibility within schema 1.
#pragma once

#include <cstdint>
#include <ctime>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace tona::update {

constexpr size_t kMaxManifestBytes = 1 << 20;
constexpr size_t kMaxFiles = 1024;
constexpr size_t kMaxPlatformFiles = 256;
constexpr uint64_t kMaxTotalBytes = 4ull << 30;
constexpr size_t kMaxPlatformLength = 48;
constexpr std::string_view kProduct = "tona";
constexpr std::string_view kPlatformLinux = "linux-x86_64-hip";
// One Linux CUDA build for NVIDIA RTX 30 / 40 / 50 series GPUs (the CUDA fatbinary); its server is bin/tona-server
constexpr std::string_view kPlatformLinuxCuda = "linux-x86_64-cuda";
constexpr std::string_view kPlatformMacos = "macos-arm64";
// Windows platforms: plain CPU, NVIDIA CUDA fatbinary (RTX 30/40/50 series), and AMD HIP fatbinary
// (RDNA3 gfx1101, RDNA4 gfx1200/gfx1201); all ship bin/tona-server.exe
constexpr std::string_view kPlatformWindows = "windows-x86_64";
constexpr std::string_view kPlatformWindowsCuda = "windows-x86_64-cuda";
constexpr std::string_view kPlatformWindowsHip = "windows-x86_64-hip";
constexpr std::string_view kPlatformAny = "any";  // a file that is the same on every platform (the `tona` script)
#if defined(__APPLE__)
constexpr std::string_view kPlatform = kPlatformMacos;
#elif defined(_WIN32)
#if defined(TONA_HAVE_CUDA)
constexpr std::string_view kPlatform = kPlatformWindowsCuda;
#elif defined(TONA_PLATFORM_HIP)
constexpr std::string_view kPlatform = kPlatformWindowsHip;
#else
constexpr std::string_view kPlatform = kPlatformWindows;
#endif
#elif defined(TONA_PLATFORM_CUDA)
constexpr std::string_view kPlatform = kPlatformLinuxCuda;
#else
constexpr std::string_view kPlatform = kPlatformLinux;
#endif
constexpr bool is_windows_platform(std::string_view platform) { return platform.starts_with("windows-"); }
constexpr bool is_known_platform(std::string_view platform) {
    return platform == kPlatformLinux || platform == kPlatformLinuxCuda || platform == kPlatformMacos ||
           platform == kPlatformWindows || platform == kPlatformWindowsCuda || platform == kPlatformWindowsHip;
}
constexpr bool is_platform_alnum(char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); }
// Strict syntax check for platform slugs (including future platforms and "any"):
// [a-z0-9_-], 1..48 chars, must start and end with [a-z0-9].
constexpr bool is_valid_platform_slug(std::string_view platform) {
    if (platform.empty() || platform.size() > kMaxPlatformLength) return false;
    if (!is_platform_alnum(platform.front()) || !is_platform_alnum(platform.back())) return false;
    for (const char c : platform) {
        if (!is_platform_alnum(c) && c != '-' && c != '_') return false;
    }
    return true;
}
// The server of this platform's release, the file the switch starts
constexpr std::string_view kServerPath = is_windows_platform(kPlatform) ? "bin/tona-server.exe" : "bin/tona-server";

// The path of the server in a release of this platform: the Windows program has its extension
inline std::string server_path_for(std::string_view platform) {
    return is_windows_platform(platform) ? "bin/tona-server.exe" : "bin/tona-server";
}

struct ManifestFile {
    std::string asset;     // flat name of the release asset
    std::string platform;  // valid platform slug (e.g. kPlatform* or kPlatformAny)
    std::string area;      // "bin" or "runtime"
    std::string name;      // file name inside the area
    uint64_t size = 0;
    std::string sha256;  // 64 lowercase hex
    int mode = 0;        // 0755 or 0644
};

struct Manifest {
    std::string version;  // digits and dots, safe as a directory name
    uint64_t seq = 0;
    std::time_t released = 0;
    std::time_t expires = 0;
    std::string commit;
    std::map<std::string, std::string> runtime_locks;  // platform slug -> 64 lowercase hex
    std::string runtime_lock_sha256;                   // resolved runtime lock for ctx.platform
    bool security = false;
    std::string changelog;
    std::vector<ManifestFile> files;  // only the files of the platform asked for and of "any"

    // Whether this platform has a shared runtime directory (e.g. the ROCm libraries); the Mac release has none
    bool has_runtime() const;
    // First 12 hex characters of runtime_lock_sha256: names the shared runtime directory
    std::string lock_id() const { return runtime_lock_sha256.size() >= 12 ? runtime_lock_sha256.substr(0, 12) : ""; }
    uint64_t total_bytes() const;
};

// What the caller already knows about the world; the manifest is checked against it
struct ManifestContext {
    std::string platform = std::string(kPlatform);
    std::time_t now = 0;
    uint64_t last_seq = 0;  // highest seq accepted so far; a lower one is a rollback
};

struct ManifestResult {
    bool ok = false;
    std::string error;
    Manifest manifest;
};

// The trusted comment every signature of schema 1 carries: exactly "tona schema=1 seq=<n> version=<v>"
std::string expected_trusted_comment(const Manifest& m);

// Parses and validates `text`. `trusted_comment` is the one the signature covers; it must match the manifest.
ManifestResult parse_manifest(std::string_view text, std::string_view trusted_comment, const ManifestContext& ctx);

// Parses "YYYY-MM-DDTHH:MM:SSZ" (UTC, nothing else); false for any other shape or an impossible date
bool parse_utc_time(std::string_view s, std::time_t& out);

// True for a release version string: "X.Y.Z" or "X.Y.Z-rc.N" (bounded decimal groups, safe as a directory name)
bool is_valid_version(std::string_view v);

// True when both strings are valid release versions and `candidate` is strictly newer than `current`
bool is_newer_version(std::string_view candidate, std::string_view current);

}  // namespace tona::update
