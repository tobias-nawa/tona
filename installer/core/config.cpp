// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/config.h"

#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#include "core/catalog.h"
#include "core/context_plan.h"
#include "core/flow.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::install {

std::string unique_tmp_path(const std::string& path) {
    static std::atomic<unsigned> counter{0};
#ifdef _WIN32
    const unsigned long pid = ::GetCurrentProcessId();
#else
    const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
    const size_t thread = std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xffffff;
    return std::format("{}.{}.{:x}.{}.new", path, pid, thread, counter.fetch_add(1));
}

FileLock::FileLock(const std::string& path) {
    const std::string lock = path + ".lock";
    lock_path_ = lock;
    std::error_code ec;
    fs::create_directories(fs::path(lock).parent_path(), ec);
    constexpr int kTries = 200;  // x 50 ms
#ifdef _WIN32
    // No share mode: a second open fails while the first holds the handle
    for (int i = 0; i < kTries && handle_ == kNone; ++i) {
        const HANDLE h =
            ::CreateFileA(lock.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE)
            handle_ = reinterpret_cast<long long>(h);
        else
            ::Sleep(50);
    }
#else
    for (int i = 0; i < kTries; ++i) {
        const int fd = ::open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) return;
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
            // The holder before us removes the file on release. A lock on that removed file would not exclude a
            // later writer, which creates a new one: keep the lock only when the path still names this file.
            struct stat on_disk;
            struct stat opened;
            if (::stat(lock.c_str(), &on_disk) == 0 && ::fstat(fd, &opened) == 0 && on_disk.st_ino == opened.st_ino &&
                on_disk.st_dev == opened.st_dev) {
                handle_ = fd;
                return;
            }
            ::close(fd);
            continue;
        }
        ::close(fd);
        ::usleep(50'000);
    }
#endif
}

FileLock::~FileLock() {
    if (handle_ == kNone) return;
#ifdef _WIN32
    ::CloseHandle(reinterpret_cast<HANDLE>(handle_));
    ::DeleteFileA(lock_path_.c_str());  // fails while a waiting process has it open: that one removes it later
#else
    ::unlink(lock_path_.c_str());        // before the close, while the lock is held: a waiter then sees the file gone
    ::close(static_cast<int>(handle_));  // closing drops the flock
#endif
}

namespace {

// bash (the scripts read work/tona.conf) takes a backslash as an escape: C:\tona\work becomes C:tonawork. Windows
// accepts / everywhere, so the file holds the generic form.
std::string generic(const std::string& path) { return with_separator(path, '/'); }

std::string model_file(const std::string& repo, const std::string& id) {
    for (const ModelInfo& m : load_catalog(repo))
        if (m.id == id)
            return generic((fs::path(repo) / "work" / "models" / id / m.first_file).lexically_normal().string());
    return {};
}

// The reason when the file cannot be written ("" when it is): the folder, a read-only disk, or a full one each read
// differently to the user, so the system's own words go into the message.
std::string write_text_atomic(const std::string& path, const std::string& text) {
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    if (ec) return path + ": cannot write: " + ec.message();
    const std::string tmp = unique_tmp_path(path);
    std::FILE* f = std::fopen(tmp.c_str(), "wbx");  // x: never write into a file another writer created
    if (!f) return path + ": cannot write: " + std::strerror(errno);
    bool ok = text.empty() || std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (ok) ok = std::fflush(f) == 0;
#ifdef _WIN32
    if (ok) ok = ::_commit(::_fileno(f)) == 0;
#else
    if (ok) ok = ::fsync(::fileno(f)) == 0;
#endif
    const int write_errno = errno;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        fs::remove(tmp, ec);
        return path + ": cannot write: " + std::strerror(write_errno);
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        const std::string why = ec.message();
        fs::remove(tmp, ec);
        return path + ": cannot write: " + why;
    }
    return "";
}

std::string unquote(std::string v) {
    if (v.size() < 2 || v.front() != v.back()) return v;
    if (v.front() == '"') return v.substr(1, v.size() - 2);
    if (v.front() != '\'') return v;
    const std::string inner = v.substr(1, v.size() - 2);
    std::string out;
    out.reserve(inner.size());
    constexpr std::string_view kEsc = "'\\''";
    for (size_t i = 0; i < inner.size();) {
        if (std::string_view(inner).substr(i).starts_with(kEsc)) {
            out.push_back('\'');
            i += kEsc.size();
        } else {
            out.push_back(inner[i++]);
        }
    }
    return out;
}

Values parse(const std::string& text) {
    std::istringstream in(text);
    Values v;
    for (std::string line; std::getline(in, line);) {
        line = trim(line);
        const auto p = line.find('=');
        if (line.empty() || line[0] == '#' || p == std::string::npos) continue;
        v[line.substr(0, p)] = unquote(line.substr(p + 1));
    }
    return v;
}

template <typename T>
void read_number(const Values& v, const char* key, T& out) {
    const auto it = v.find(key);
    if (it == v.end() || it->second.empty()) return;
    char* end = nullptr;
    const double d = std::strtod(it->second.c_str(), &end);
    if (end != it->second.c_str() + it->second.size() || !std::isfinite(d)) return;  // not a number: keep the default
    if constexpr (std::is_integral_v<T>) {
        if (d < static_cast<double>(std::numeric_limits<T>::min()) ||
            d > static_cast<double>(std::numeric_limits<T>::max()))
            return;
    }
    out = static_cast<T>(d);
}

// A memory limit in GB: 0 or less means "not set" (the engine's own default, as an empty value), so the recommendation
// passed in as the default stays. A 0 GB limit would leave the engine no room at all.
void read_limit(const Values& v, const char* key, double& out) {
    double d = 0;
    read_number(v, key, d);
    if (d > 0) out = d;
}

// What the pages asked (flow.h, room.h)
void read_page_choices(const Values& v, Settings& s) {
    if (v.contains("TONA_MODELS")) s.models = split_list(v.at("TONA_MODELS"));
    if (v.contains("TONA_LANGS")) s.languages = split_list(v.at("TONA_LANGS")), s.languages_known = true;
    if (v.contains("TONA_DOCUMENTS")) s.documents_known = true;
    if (v.contains("TONA_KNOWLEDGE_LANGS")) s.knowledge_languages = split_list(v.at("TONA_KNOWLEDGE_LANGS"));
    if (v.contains("TONA_USE")) s.use = v.at("TONA_USE");
    if (v.contains("TONA_PRIORITY")) s.priority = v.at("TONA_PRIORITY");
    if (v.contains("TONA_CTX_AUTO")) s.ctx_auto = v.at("TONA_CTX_AUTO") != "0";
    if (v.contains("TONA_BACKEND")) s.backend = v.at("TONA_BACKEND");
    if (v.contains("TONA_MODELS_DIR")) s.models_dir = v.at("TONA_MODELS_DIR");
    if (v.contains("TONA_CACHE_DIR")) s.cache_dir = v.at("TONA_CACHE_DIR");
    if (v.contains("TONA_NETWORK")) s.network = v.at("TONA_NETWORK") == "1";
    if (v.contains("TONA_IDLE_UNLOAD_S"))
        s.idle_unload = std::strtoll(v.at("TONA_IDLE_UNLOAD_S").c_str(), nullptr, 10) > 0;
}

std::string parse_drafter_choice(const std::string& d) {
    if (d.starts_with("--mtp") || d == "mtp") return "mtp";
    if (d.starts_with("--dflash") || d == "dflash") return "dflash";
    return "none";
}

void read_choices(const Values& v, Settings& s) {
    read_page_choices(v, s);
    if (v.contains("TONA_EFFORT")) s.effort = v.at("TONA_EFFORT");
    if (v.contains("TONA_OEA_K0")) s.oea = v.at("TONA_OEA_K0") != "0";
    if (v.contains("TONA_CLOCK_HOLD")) s.clock_hold = v.at("TONA_CLOCK_HOLD") == "1" || v.at("TONA_CLOCK_HOLD") == "2";
    if (v.contains("TONA_ROLE_EFFORT")) s.role_effort = v.at("TONA_ROLE_EFFORT");
    if (v.contains("TONA_API_KEY_FILE")) s.api_key = v.at("TONA_API_KEY_FILE") != "none";
    if (s.network) s.api_key = true;  // LAN access always requires an API key
    if (v.contains("TONA_DRAFTER")) s.drafter = parse_drafter_choice(v.at("TONA_DRAFTER"));
    if (v.contains("TONA_MODEL_ID")) s.model = v.at("TONA_MODEL_ID");
    if (v.contains("TONA_MODEL"))  // work/models/<id>/<file>
        if (const fs::path m = v.at("TONA_MODEL"); m.has_parent_path()) s.model = m.parent_path().filename().string();
}

}  // namespace

namespace {

struct NumberRule {
    const char* key;
    double min, max;
    bool whole;
};

}  // namespace

std::vector<std::string> invalid_values(const Values& v) {
    // Ranges as `tona config set` accepts them (client/settings.cpp) and the planner allows (context_plan.h)
    static const NumberRule rules[] = {
        {"TONA_PORT", 1, 65535, true},   {"TONA_SEQS", 1, kMaxAgents, true}, {"TONA_CTX", 1, 1048576, true},
        {"TONA_RAM_GB", 0, 4096, false}, {"TONA_VRAM_GB", 0, 1024, false},   {"TONA_PROMPT_CACHE_GB", 0, 1024, false},
    };
    std::vector<std::string> out;
    for (const NumberRule& r : rules) {
        const auto it = v.find(r.key);
        if (it == v.end() || it->second.empty()) continue;
        char* end = nullptr;
        const double d = std::strtod(it->second.c_str(), &end);
        const std::string what = std::string(r.key) + "=" + it->second + ": ";
        if (end != it->second.c_str() + it->second.size() || !std::isfinite(d))
            out.push_back(what + "not a number");
        else if (d < r.min || d > r.max || (r.whole && d != std::floor(d)))
            out.push_back(what + std::format("outside {:g} to {:g}", r.min, r.max));
    }
    return out;
}

std::vector<std::string> split_list(const std::string& csv) {
    std::vector<std::string> out;
    size_t from = 0;
    while (from <= csv.size()) {
        const size_t to = csv.find(',', from);
        const std::string part = csv.substr(from, to == std::string::npos ? std::string::npos : to - from);
        if (!part.empty()) out.push_back(part);
        if (to == std::string::npos) break;
        from = to + 1;
    }
    return out;
}

std::string join_list(const std::vector<std::string>& v) {
    std::string o;
    for (const std::string& x : v) o += (o.empty() ? "" : ",") + x;
    return o;
}

std::string conf_path(const std::string& repo) { return (fs::path(repo) / "work/tona.conf").string(); }

std::string vram_limit_line(const Settings& s, bool quoted) {
    if (!s.vram_limit) return {};
    const std::string v = std::format("{:g}", s.vram_gb);
    return "TONA_VRAM_GB=" + (quoted ? quote(v) : v) + "\n";
}

namespace {

std::string agents_conf_block(const Settings& s) {
    std::string o = "TONA_SEQS_AUTO=" + quote(s.agents_auto ? "1" : "0") + "\n";
    if (!engine_picks_agents(s)) o += "TONA_SEQS=" + quote(std::to_string(s.seqs)) + "\n";
    return o;
}

}  // namespace

std::string render(const Settings& s, const std::string& repo) {
    std::string o = "# written by tona setup; to change: run tona setup, or edit here and restart the server\n";
    auto kv = [&](const std::string& k, const std::string& v) { o += k + "=" + quote(v) + "\n"; };
    kv("TONA_MODEL_ID", s.model);
    kv("TONA_MODEL", model_file(repo, s.model));
    const std::string drafter = drafter_entry_id(s.drafter, s.model);
    kv("TONA_DRAFTER", drafter.empty() ? "" : "--" + s.drafter + " " + model_file(repo, drafter));
    kv("TONA_PROFILE", s.model.empty() ? "" : generic((fs::path(repo) / "work/profile" / (s.model + ".bin")).string()));
    kv("TONA_PORT", std::to_string(s.port));
    kv("TONA_CTX", std::to_string(s.ctx));
    kv("TONA_CTX_AUTO", s.ctx_auto ? "1" : "0");
    o += agents_conf_block(s);
    kv("TONA_RAM_GB", std::format("{:g}", s.ram_gb));
    o += vram_limit_line(s, true);
    kv("TONA_EFFORT", s.effort);
    kv("TONA_OEA_K0", s.oea ? "7" : "0");
    if (!s.role_effort.empty()) kv("TONA_ROLE_EFFORT", s.role_effort);
    kv("TONA_CLOCK_HOLD", s.clock_hold ? "1" : "0");
    kv("TONA_API_KEY_FILE", (s.api_key || s.network) ? generic(config_dir() + "/api-key") : "none");
    kv("TONA_NETWORK", s.network ? "1" : "0");
    kv("TONA_IDLE_UNLOAD_S", std::to_string(s.idle_unload ? kDefaultIdleUnloadS : 0));
    kv("TONA_PROMPT_CACHE_GB", std::format("{:g}", s.prompt_cache_gb));
    kv("TONA_MODELS", join_list(models_of(s)));
    kv("TONA_LANGS", join_list(s.languages));
    kv("TONA_DOCUMENTS", documents_chosen(s) ? "on" : "off");
    if (!s.knowledge_languages.empty()) kv("TONA_KNOWLEDGE_LANGS", join_list(s.knowledge_languages));
    kv("TONA_USE", s.use);
    kv("TONA_PRIORITY", s.priority);
    for (const auto& [key, value] : {std::pair{"TONA_BACKEND", s.backend},
                                     {"TONA_MODELS_DIR", generic(s.models_dir)},
                                     {"TONA_CACHE_DIR", generic(s.cache_dir)}})
        if (!value.empty()) kv(key, value);
    return o;
}

Values parse_values(const std::string& text) { return parse(text); }
Values read_values(const std::string& path) { return parse(read_file(path)); }

std::vector<std::string> cleared_optional_keys(const Settings& s) {
    std::vector<std::string> keys;
    if (!s.vram_limit) keys.emplace_back("TONA_VRAM_GB");
    if (engine_picks_agents(s)) keys.emplace_back("TONA_SEQS");
    if (s.knowledge_languages.empty()) keys.emplace_back("TONA_KNOWLEDGE_LANGS");
    if (s.role_effort.empty()) keys.emplace_back("TONA_ROLE_EFFORT");
    if (s.backend.empty()) keys.emplace_back("TONA_BACKEND");
    if (s.models_dir.empty()) keys.emplace_back("TONA_MODELS_DIR");
    if (s.cache_dir.empty()) keys.emplace_back("TONA_CACHE_DIR");
    return keys;
}

std::string set_values(const std::string& path, const Values& changes, const std::vector<std::string>& erase_keys) {
    const FileLock lock(path);  // read and write as one step, or a second writer's keys are lost
    std::string out;
    Values pending = changes;
    std::istringstream in(read_file(path));
    for (std::string line; std::getline(in, line);) {
        const auto p = line.find('=');
        const std::string key = p == std::string::npos || line.empty() || line[0] == '#' ? "" : trim(line.substr(0, p));
        if (const auto it = pending.find(key); !key.empty() && it != pending.end()) {
            out += key + "=" + quote(it->second) + "\n";
            pending.erase(it);
        } else if (!key.empty() && std::find(erase_keys.begin(), erase_keys.end(), key) != erase_keys.end()) {
            continue;
        } else {
            out += line + "\n";
        }
    }
    for (const auto& [k, v] : pending) out += k + "=" + quote(v) + "\n";
    return write_text_atomic(path, out);
}

Settings load(const std::string& path, Settings s) {
    const Values v = parse(read_file(path));
    read_number(v, "TONA_PORT", s.port);
    read_number(v, "TONA_CTX", s.ctx);
    read_number(v, "TONA_SEQS", s.seqs);
    // A file from before the choice has a number (kept) or none (automatic)
    s.agents_auto = v.contains("TONA_SEQS_AUTO") ? v.at("TONA_SEQS_AUTO") != "0" : !v.contains("TONA_SEQS");
    read_limit(v, "TONA_RAM_GB", s.ram_gb);
    read_limit(v, "TONA_VRAM_GB", s.vram_gb);
    s.vram_limit = v.contains("TONA_VRAM_GB") && s.vram_gb > 0 && std::stod(v.at("TONA_VRAM_GB")) > 0;
    read_number(v, "TONA_PROMPT_CACHE_GB", s.prompt_cache_gb);
    read_choices(v, s);
    return s;
}

std::vector<std::string> server_changes(const Settings& running, const Settings& now, const std::string& repo) {
    // The keys the server reads at its start (the others, such as the languages, only steer setup), in the words the
    // person sees; two keys of one setting name it once
    static const std::pair<const char*, const char*> kRead[] = {
        {"TONA_MODEL_ID", "model"},
        {"TONA_DRAFTER", "drafter"},
        {"TONA_MODELS", "models"},
        {"TONA_CTX", "context"},
        {"TONA_CTX_AUTO", "context"},
        {"TONA_SEQS", "parallel agents"},
        {"TONA_SEQS_AUTO", "parallel agents"},
        {"TONA_PORT", "port"},
        {"TONA_NETWORK", "network access"},
        {"TONA_API_KEY_FILE", "API key"},
        {"TONA_VRAM_GB", "VRAM limit"},
        {"TONA_RAM_GB", "RAM limit"},
        {"TONA_PROMPT_CACHE_GB", "prompt cache"},
        {"TONA_BACKEND", "backend"},
        {"TONA_EFFORT", "thinking effort"},
        {"TONA_ROLE_EFFORT", "thinking effort"},
        {"TONA_OEA_K0", "shared experts"},
        {"TONA_CLOCK_HOLD", "GPU clock"},
        {"TONA_IDLE_UNLOAD_S", "idle unload"},
        {"TONA_MODELS_DIR", "models folder"},
        {"TONA_CACHE_DIR", "cache folder"},
    };
    const Values before = parse(render(running, repo)), after = parse(render(now, repo));
    const auto value = [](const Values& v, const char* k) { return v.contains(k) ? v.at(k) : std::string(); };
    std::vector<std::string> names;
    for (const auto& [key, name] : kRead)
        if (value(before, key) != value(after, key) && std::find(names.begin(), names.end(), name) == names.end())
            names.emplace_back(name);
    return names;
}

std::string save_checked(const Settings& s, const std::string& repo) {
    const std::string path = conf_path(repo);
    const FileLock lock(path);
    // Keys the installer does not own (the client's own, e.g. TONA_PRIORITY) survive a save
    const Values old = read_values(path), mine = parse(render(s, repo));
    const std::vector<std::string> cleared = cleared_optional_keys(s);
    std::string text = render(s, repo);
    for (const auto& [k, v] : old) {
        if (!mine.contains(k) && std::find(cleared.begin(), cleared.end(), k) == cleared.end())
            text += k + "=" + quote(v) + "\n";
    }
    return write_text_atomic(path, text);
}

bool save(const Settings& s, const std::string& repo) { return save_checked(s, repo).empty(); }

namespace {

std::filesystem::path weak_norm(const std::string& p) {
    std::error_code ec;
    std::filesystem::path n = std::filesystem::weakly_canonical(p, ec);
    if (ec) n = std::filesystem::path(p).lexically_normal();
    while (!n.has_filename() && n.has_parent_path() && n != n.root_path()) n = n.parent_path();
    return n;
}

bool path_within(const std::filesystem::path& inner, const std::filesystem::path& outer) {
    auto o = outer.begin();
    auto i = inner.begin();
    for (; o != outer.end(); ++o, ++i)
        if (i == inner.end() || *i != *o) return false;
    return true;
}

}  // namespace

std::string models_dir_conflict(const std::string& root, const std::string& models_dir) {
    if (root.empty() || models_dir.empty()) return {};
    const std::filesystem::path r = weak_norm(root), m = weak_norm(models_dir);
    if (path_within(r, m))
        return "the models folder " + models_dir + " is the install folder " + root + " or contains it";
    if (path_within(m, r / "app")) return "the models folder " + models_dir + " is inside the app data folder";
    return {};
}

std::string models_dir_problem(const std::string& root, const std::string& models_dir) {
    if (models_dir.empty()) return "Type the folder for the models.";
    if (std::string bad = models_dir_conflict(root, models_dir); !bad.empty()) return bad;
    namespace fs = std::filesystem;
    std::error_code ec;
    // The folder is made by the download: what has to be there and writable is its nearest existing parent
    fs::path at = weak_norm(models_dir);
    while (!at.empty() && !fs::exists(at, ec) && at.has_parent_path() && at.parent_path() != at) at = at.parent_path();
    if (!fs::exists(at, ec)) return "Tona cannot reach " + models_dir + ".";
    if (!fs::is_directory(at, ec)) return "This is a file, not a folder: " + at.string();
#ifdef _WIN32
    const bool writable = (fs::status(at, ec).permissions() & fs::perms::owner_write) != fs::perms::none;
#else
    const bool writable = ::access(at.c_str(), W_OK | X_OK) == 0;
#endif
    return writable ? std::string{} : "Tona cannot write to " + at.string() + ".";
}

}  // namespace tona::install
