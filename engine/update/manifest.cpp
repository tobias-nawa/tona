// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "update/manifest.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <ctime>
#include <format>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

#include "third_party/nlohmann/json.hpp"
#include "update/crypto.h"

namespace tona::update {

namespace {

using nlohmann::json;

constexpr int kMaxJsonDepth = 6;
constexpr size_t kMaxObjectKeys = 64;
constexpr size_t kMaxChangelogBytes = 16384;
constexpr uint64_t kMaxSeq = 1ull << 53;  // exact in a JSON double, so no parser can round it
constexpr size_t kMaxNameLength = 100;

struct Invalid : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// nlohmann::json keeps the last of two equal keys silently; a signed document must not be ambiguous, so the parse
// callback sees every key and rejects a repeat within one object as well as unbounded key fan-out.
json parse_no_duplicates(std::string_view text) {
    std::vector<std::set<std::string>> seen;
    const json::parser_callback_t cb = [&](int depth, json::parse_event_t event, json& parsed) {
        if (depth > kMaxJsonDepth) throw Invalid("manifest nests too deeply");
        if (event == json::parse_event_t::object_start) {
            seen.emplace_back();
        } else if (event == json::parse_event_t::object_end) {
            seen.pop_back();
        } else if (event == json::parse_event_t::key) {
            if (!seen.back().insert(parsed.get<std::string>()).second)
                throw Invalid("duplicate key \"" + parsed.get<std::string>() + "\"");
            if (seen.back().size() > kMaxObjectKeys) throw Invalid("manifest object has too many keys");
        }
        return true;
    };
    try {
        return json::parse(text.begin(), text.end(), cb, true, false);
    } catch (const json::exception& e) {
        throw Invalid(std::string("not valid JSON: ") + e.what());
    }
}

// The object must contain all required keys; bounded unknown optional keys are ignored for schema-1 forward
// compatibility.
void require_keys(const json& obj, std::initializer_list<const char*> required, const char* what) {
    if (!obj.is_object()) throw Invalid(std::string(what) + " is not an object");
    for (const char* k : required)
        if (!obj.contains(k)) throw Invalid(std::string("missing key \"") + k + "\" in " + what);
}

const std::string& text_of(const json& obj, const char* key) {
    const json& v = obj.at(key);
    if (!v.is_string()) throw Invalid(std::string("\"") + key + "\" is not a string");
    return v.get_ref<const std::string&>();
}

uint64_t number_of(const json& obj, const char* key, uint64_t min, uint64_t max) {
    const json& v = obj.at(key);
    if (!v.is_number_unsigned()) throw Invalid(std::string("\"") + key + "\" is not a non-negative integer");
    const uint64_t n = v.get<uint64_t>();
    if (n < min || n > max) throw Invalid(std::string("\"") + key + "\" is out of range");
    return n;
}

bool name_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
           c == '+' || c == '-';
}

// One path segment or asset name: [A-Za-z0-9._+-], no leading dot (which also excludes "." and ".."), bounded length
bool valid_name(std::string_view s) {
    return !s.empty() && s.size() <= kMaxNameLength && s[0] != '.' && std::all_of(s.begin(), s.end(), name_char);
}

bool valid_rc_suffix(std::string_view suffix) {
    if (!suffix.starts_with("-rc.")) return false;
    const std::string_view num = suffix.substr(4);
    if (num.empty() || num.size() > 6 || num[0] == '0') return false;
    return std::all_of(num.begin(), num.end(), [](char c) { return c >= '0' && c <= '9'; });
}

bool valid_version(std::string_view v) { return is_valid_version(v); }

struct ParsedVersion {
    uint32_t major = 0;
    uint32_t minor = 0;
    uint32_t patch = 0;
    bool is_rc = false;
    uint32_t rc = 0;
};

bool parse_uint(std::string_view s, uint32_t& out) {
    uint32_t val = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = val;
    return true;
}

bool parse_version(std::string_view v, ParsedVersion& out) {
    if (!is_valid_version(v)) return false;
    const size_t dash = v.find('-');
    const std::string_view core = dash == std::string_view::npos ? v : v.substr(0, dash);
    const size_t d1 = core.find('.');
    const size_t d2 = core.find('.', d1 + 1);
    if (!parse_uint(core.substr(0, d1), out.major) || !parse_uint(core.substr(d1 + 1, d2 - d1 - 1), out.minor) ||
        !parse_uint(core.substr(d2 + 1), out.patch))
        return false;
    if (dash != std::string_view::npos) {
        out.is_rc = true;
        if (!parse_uint(v.substr(dash + 4), out.rc)) return false;
    }
    return true;
}

std::time_t time_of(const json& obj, const char* key) {
    std::time_t t = 0;
    if (!parse_utc_time(text_of(obj, key), t)) throw Invalid(std::string("\"") + key + "\" is not a UTC time");
    return t;
}

ManifestFile file_of(const json& entry) {
    require_keys(entry, {"asset", "path", "platform", "size", "sha256", "mode"}, "file entry");
    ManifestFile f;
    f.asset = text_of(entry, "asset");
    f.platform = text_of(entry, "platform");
    if (!is_valid_platform_slug(f.platform)) throw Invalid("invalid platform \"" + f.platform + "\" of " + f.asset);
    if (!valid_name(f.asset)) throw Invalid("bad asset name \"" + f.asset + "\"");
    const std::string& path = text_of(entry, "path");
    const size_t slash = path.find('/');
    if (slash == std::string::npos || path.find('/', slash + 1) != std::string::npos)
        throw Invalid("path must have exactly two segments: " + path);
    f.area = path.substr(0, slash);
    f.name = path.substr(slash + 1);
    if ((f.area != "bin" && f.area != "runtime") || !valid_name(f.name)) throw Invalid("bad path: " + path);
    f.size = number_of(entry, "size", 1, kMaxTotalBytes);
    f.sha256 = text_of(entry, "sha256");
    if (!is_lower_hex(f.sha256, 64)) throw Invalid("sha256 of " + path + " is not 64 lowercase hex digits");
    const std::string& mode = text_of(entry, "mode");
    if (mode != "0755" && mode != "0644") throw Invalid("mode of " + path + " must be 0755 or 0644");
    f.mode = mode == "0755" ? 0755 : 0644;
    return f;
}

// A path is unique within a platform; a file of "any" takes the path on every platform. All platforms are checked,
// not only the client's own, so that the manifest means the same to every client.
void check_paths(const std::vector<ManifestFile>& files) {
    std::map<std::string, std::set<std::string>> by_platform;
    for (const ManifestFile& f : files) {
        const std::string path = f.area + "/" + f.name;
        if (!by_platform[f.platform].insert(path).second)
            throw Invalid("duplicate path " + path + " for " + f.platform);
    }
    for (const std::string& path : by_platform[std::string(kPlatformAny)])
        for (const auto& [platform, paths] : by_platform)
            if (platform != kPlatformAny && paths.contains(path))
                throw Invalid("path " + path + " is both for any platform and for a single one");
}

void check_platform_limits(const std::vector<ManifestFile>& all) {
    uint64_t any_bytes = 0;
    size_t any_count = 0;
    std::map<std::string, uint64_t> plat_bytes;
    std::map<std::string, size_t> plat_count;
    for (const ManifestFile& f : all) {
        if (f.platform == kPlatformAny) {
            if (any_bytes > kMaxTotalBytes - f.size) throw Invalid("total size exceeds 4 GiB for any");
            any_bytes += f.size;
            any_count++;
        } else {
            uint64_t& b = plat_bytes[f.platform];
            if (b > kMaxTotalBytes - f.size) throw Invalid("total size exceeds 4 GiB for " + f.platform);
            b += f.size;
            plat_count[f.platform]++;
        }
    }
    if (any_count > kMaxPlatformFiles) throw Invalid("too many files for any (max 256)");
    for (const auto& [platform, bytes] : plat_bytes) {
        if (bytes > kMaxTotalBytes - any_bytes) throw Invalid("total size exceeds 4 GiB for " + platform);
        if (plat_count[platform] + any_count > kMaxPlatformFiles)
            throw Invalid("too many files for " + platform + " (max 256)");
    }
}

void check_files(const json& list, Manifest& m, const ManifestContext& ctx) {
    if (!list.is_array() || list.empty() || list.size() > kMaxFiles)
        throw Invalid("\"files\" must hold 1 to 1024 entries");
    std::vector<ManifestFile> all;
    std::set<std::string> assets;
    for (const json& entry : list) {
        ManifestFile f = file_of(entry);
        if (!assets.insert(f.asset).second) throw Invalid("duplicate asset " + f.asset);
        all.push_back(std::move(f));
    }
    check_platform_limits(all);
    check_paths(all);
    std::set<std::string> paths;
    for (ManifestFile& f : all) {
        if (f.platform != ctx.platform && f.platform != kPlatformAny) continue;
        paths.insert(f.area + "/" + f.name);
        m.files.push_back(std::move(f));
    }
    // The switch starts bin/tona-server; a release without it for this platform cannot be right
    const std::string server = server_path_for(ctx.platform);
    if (!paths.contains(server)) throw Invalid(server + " is missing for " + ctx.platform);
}

void check_legacy_rocm_lock(const json& j, Manifest& m) {
    if (!j.contains("rocm_lock_sha256")) return;
    const std::string& legacy = text_of(j, "rocm_lock_sha256");
    if (legacy.empty()) return;
    if (!is_lower_hex(legacy, 64)) throw Invalid("rocm_lock_sha256 is not 64 lowercase hex digits");
    const std::string linux_key(kPlatformLinux);
    if (const auto it = m.runtime_locks.find(linux_key); it != m.runtime_locks.end() && it->second != legacy)
        throw Invalid("rocm_lock_sha256 conflicts with runtime_locks");
    m.runtime_locks.try_emplace(linux_key, legacy);
}

void check_runtime_locks(const json& j, Manifest& m) {
    if (j.contains("runtime_locks")) {
        const json& locks = j.at("runtime_locks");
        if (!locks.is_object()) throw Invalid("\"runtime_locks\" is not an object");
        for (const auto& [plat, val] : locks.items()) {
            if (!is_valid_platform_slug(plat) || plat == kPlatformAny)
                throw Invalid("invalid platform \"" + plat + "\" in runtime_locks");
            if (!val.is_string() || !is_lower_hex(val.get_ref<const std::string&>(), 64))
                throw Invalid("runtime_locks[\"" + plat + "\"] is not 64 lowercase hex digits");
            m.runtime_locks[plat] = val.get<std::string>();
        }
    }
    check_legacy_rocm_lock(j, m);
}

void check_text_fields(const json& j, Manifest& m) {
    m.version = text_of(j, "version");
    if (!valid_version(m.version)) throw Invalid("version must be three dot-separated numbers");
    m.commit = text_of(j, "commit");
    if (!is_lower_hex(m.commit, 40)) throw Invalid("commit is not 40 lowercase hex digits");
    const std::string& severity = text_of(j, "severity");
    if (severity != "normal" && severity != "security") throw Invalid("severity must be normal or security");
    m.security = severity == "security";
    m.changelog = text_of(j, "changelog");
    if (m.changelog.size() > kMaxChangelogBytes) throw Invalid("changelog is too long");
    // The changelog is drawn in a terminal: escape sequences must not get through
    for (const char c : m.changelog) {
        const auto u = static_cast<unsigned char>(c);
        if ((u < 0x20 && c != '\n') || u == 0x7f) throw Invalid("changelog contains a control character");
    }
}

void check_header(const json& j) {
    if (number_of(j, "schema", 0, 1000) != 1) throw Invalid("unsupported schema");
    if (text_of(j, "product") != kProduct) throw Invalid("manifest is for another product");
}

void check_freshness(const Manifest& m, const ManifestContext& ctx) {
    if (m.seq < ctx.last_seq)
        throw Invalid(std::format("seq {} is older than the last accepted {}", m.seq, ctx.last_seq));
    if (m.expires <= ctx.now) throw Invalid("manifest has expired");
    if (m.released > m.expires) throw Invalid("manifest is released after it expires");
}

Manifest build(std::string_view text, std::string_view trusted_comment, const ManifestContext& ctx) {
    const json j = parse_no_duplicates(text);
    require_keys(
        j, {"schema", "product", "version", "seq", "released", "expires", "commit", "severity", "changelog", "files"},
        "manifest");
    check_header(j);
    Manifest m;
    check_text_fields(j, m);
    check_runtime_locks(j, m);
    m.seq = number_of(j, "seq", 1, kMaxSeq);
    m.released = time_of(j, "released");
    m.expires = time_of(j, "expires");
    if (trusted_comment != expected_trusted_comment(m)) throw Invalid("trusted comment does not match the manifest");
    check_freshness(m, ctx);
    check_files(j.at("files"), m, ctx);
    if (const auto it = m.runtime_locks.find(ctx.platform); it != m.runtime_locks.end())
        m.runtime_lock_sha256 = it->second;
    if (m.has_runtime() && !is_lower_hex(m.runtime_lock_sha256, 64))
        throw Invalid("runtime_locks[\"" + ctx.platform + "\"] is required when runtime files are present");
    return m;
}

}  // namespace

bool Manifest::has_runtime() const {
    return std::any_of(files.begin(), files.end(), [](const ManifestFile& f) { return f.area == "runtime"; });
}

uint64_t Manifest::total_bytes() const {
    uint64_t n = 0;
    for (const ManifestFile& f : files) n += f.size;
    return n;
}

std::string expected_trusted_comment(const Manifest& m) {
    return std::format("tona schema=1 seq={} version={}", m.seq, m.version);
}

namespace {

// Number made of exactly s[pos, pos+len) digits, or -1
int digits(std::string_view s, size_t pos, size_t len) {
    int v = 0;
    const char* first = s.data() + pos;
    const auto r = std::from_chars(first, first + len, v);
    return r.ec == std::errc() && r.ptr == first + len && std::isdigit(static_cast<unsigned char>(*first)) ? v : -1;
}

bool fixed_shape(std::string_view s) {
    return s.size() == 20 && s[4] == '-' && s[7] == '-' && s[10] == 'T' && s[13] == ':' && s[16] == ':' && s[19] == 'Z';
}

}  // namespace

bool parse_utc_time(std::string_view s, std::time_t& out) {
    // YYYY-MM-DDTHH:MM:SSZ: fixed positions, digits only
    if (!fixed_shape(s)) return false;
    const int fields[] = {digits(s, 0, 4),  digits(s, 5, 2),  digits(s, 8, 2),
                          digits(s, 11, 2), digits(s, 14, 2), digits(s, 17, 2)};
    if (std::any_of(std::begin(fields), std::end(fields), [](int v) { return v < 0; })) return false;
    std::tm tm{};
    tm.tm_year = fields[0] - 1900;
    tm.tm_mon = fields[1] - 1;
    tm.tm_mday = fields[2];
    tm.tm_hour = fields[3];
    tm.tm_min = fields[4];
    tm.tm_sec = fields[5];
#ifdef _WIN32
    const std::time_t t = _mkgmtime(&tm);
    if (t == static_cast<std::time_t>(-1)) return false;
    // Reformatting catches impossible dates (Feb 30, hour 24)
    std::tm back{};
    if (gmtime_s(&back, &t) != 0) return false;
#else
    const std::time_t t = timegm(&tm);
    if (t == static_cast<std::time_t>(-1)) return false;
    // Reformatting catches impossible dates (Feb 30, hour 24)
    std::tm back{};
    if (gmtime_r(&t, &back) == nullptr) return false;
#endif
    char buf[24];
    if (std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &back) == 0) return false;
    if (s != buf) return false;
    out = t;
    return true;
}

bool is_valid_version(std::string_view v) {
    const size_t dash = v.find('-');
    const std::string_view core = dash == std::string_view::npos ? v : v.substr(0, dash);
    if (dash != std::string_view::npos && !valid_rc_suffix(v.substr(dash))) return false;
    int groups = 1;
    size_t digits = 0;
    for (const char c : core) {
        if (c == '.') {
            if (digits == 0) return false;
            groups++;
            digits = 0;
        } else if (c >= '0' && c <= '9') {
            if (++digits > 6) return false;
        } else {
            return false;
        }
    }
    return groups == 3 && digits > 0;
}

bool is_newer_version(std::string_view candidate, std::string_view current) {
    ParsedVersion a;
    ParsedVersion b;
    if (!parse_version(candidate, a) || !parse_version(current, b)) return false;
    const auto key = [](const ParsedVersion& p) {
        return std::tuple{p.major, p.minor, p.patch, p.is_rc ? 0 : 1, p.rc};
    };
    return key(a) > key(b);
}

ManifestResult parse_manifest(std::string_view text, std::string_view trusted_comment, const ManifestContext& ctx) {
    ManifestResult r;
    if (text.size() > kMaxManifestBytes) {
        r.error = "manifest is larger than 1 MiB";
        return r;
    }
    try {
        r.manifest = build(text, trusted_comment, ctx);
        r.ok = true;
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    return r;
}

}  // namespace tona::update
