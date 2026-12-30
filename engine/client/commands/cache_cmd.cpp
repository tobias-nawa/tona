// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona cache clear|status [--json]: inspect or clear what is stored about conversations: Lookback's local 0600 session
// summary cache (#74) and the SSD prompt cache files of every model (#1644).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <ostream>
#include <string>
#include <vector>

#include "base/env.h"
#include "base/lookback_paths.h"
#include "base/prompt_cache_files.h"
#include "client/commands/commands_internal.h"
#include "client/commands/help.h"
#include "client/env.h"
#include "client/memory_api.h"
#include "core/config.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::client {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

bool take_flag(std::vector<std::string>& args, const std::string& flag) {
    const auto it = std::find(args.begin(), args.end(), flag);
    if (it == args.end()) return false;
    args.erase(it);
    return true;
}

struct CacheStats {
    size_t files = 0;
    size_t bytes = 0;
};

CacheStats inspect_cache(const fs::path& dir) {
    CacheStats st;
    if (dir.empty()) return st;
    std::error_code ec;
    if (!fs::exists(dir, ec)) return st;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry_ec) continue;
        const auto ext = entry.path().extension();
        if (ext != ".json" && ext != ".tmp") continue;
        const auto sz = entry.file_size(entry_ec);
        if (entry_ec) continue;
        st.files++;
        st.bytes += static_cast<size_t>(sz);
    }
    return st;
}

CacheStats clear_cache_dir(const fs::path& dir) {
    CacheStats removed;
    if (dir.empty()) return removed;
    std::error_code ec;
    if (!fs::exists(dir, ec)) return removed;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry_ec) continue;
        const auto ext = entry.path().extension();
        if (ext != ".json" && ext != ".tmp") continue;
        const auto sz = entry.file_size(entry_ec);
        if (entry_ec) continue;
        std::error_code rm_ec;
        if (fs::remove(entry.path(), rm_ec) && !rm_ec) {
            removed.files++;
            removed.bytes += static_cast<size_t>(sz);
        }
    }
    return removed;
}

// The first four bytes of a file, 0 when it has fewer
uint32_t first_word(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    uint32_t w = 0;
    in.read(reinterpret_cast<char*>(&w), sizeof w);
    return in.gcount() == static_cast<std::streamsize>(sizeof w) ? w : 0;
}

// A file of the SSD prompt cache: its extension and its first four bytes are ours, whatever else lies in the folder
bool is_prompt_cache_file(const fs::directory_entry& entry) {
    std::error_code ec;
    if (!entry.is_regular_file(ec)) return false;
    const std::string ext = entry.path().extension().string();
    if (ext == base::kPromptCacheExt) return first_word(entry.path()) == base::kPromptCacheMagic;
    if (ext == base::kPromptSegmentExt) return first_word(entry.path()) == base::kPromptSegmentMagic;
    return false;
}

// Every folder a server of this machine may write its prompt cache to, each once: the install's folder, the one in
// tona.conf, and the ones the environment names (TONA_PROMPT_CACHE is what the server reads, TONA_CACHE_DIR may point
// outside the install root)
std::vector<fs::path> prompt_cache_dirs(const Env& env) {
    std::vector<std::string> names = {env.cache_dir};
    if (!env.conf.empty()) {
        const install::Values v = install::read_values(env.conf);
        for (const char* key : {"TONA_PROMPT_CACHE", "TONA_CACHE_DIR"})
            if (const auto it = v.find(key); it != v.end()) names.push_back(it->second);
    }
    for (const char* key : {"TONA_PROMPT_CACHE", "TONA_CACHE_DIR"})
        if (const char* e = tona::env::text(key)) names.emplace_back(e);
    std::vector<fs::path> out;
    for (const std::string& n : names) {
        if (n.empty()) continue;
        std::error_code ec;
        const fs::path canon = fs::weakly_canonical(fs::path(n), ec);
        if (std::find(out.begin(), out.end(), ec ? fs::path(n) : canon) == out.end())
            out.push_back(ec ? fs::path(n) : canon);
    }
    return out;
}

CacheStats sweep_prompt_cache(const std::vector<fs::path>& dirs, bool remove) {
    CacheStats total;
    for (const fs::path& dir : dirs) {
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) continue;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (!is_prompt_cache_file(entry)) continue;
            std::error_code entry_ec;
            const auto sz = entry.file_size(entry_ec);
            if (entry_ec) continue;
            std::error_code rm_ec;
            if (remove && !(fs::remove(entry.path(), rm_ec) && !rm_ec)) continue;
            total.files++;
            total.bytes += static_cast<size_t>(sz);
        }
    }
    return total;
}

// 1,536 bytes as "1.5 KiB": the size of what was removed, in the unit a person reads
std::string readable_size(size_t bytes) {
    static constexpr const char* kUnits[] = {"bytes", "KiB", "MiB", "GiB", "TiB"};
    double v = static_cast<double>(bytes);
    size_t u = 0;
    while (v >= 1024.0 && u + 1 < std::size(kUnits)) v /= 1024.0, u++;
    char buf[48];
    std::snprintf(buf, sizeof buf, u == 0 ? "%.0f %s" : "%.1f %s", v, kUnits[u]);
    return buf;
}

enum class ForgetOutcome { NotRunning, Cleared, Failed };

struct ForgetStatus {
    ForgetOutcome outcome = ForgetOutcome::NotRunning;
    int status = 0;
    bool silent = false;
};

// A running server holds conversations in memory and in the cards as well, and writes them back when it stops. It
// drops them itself (#1644); only a refused connection means nothing is running to drop.
ForgetStatus ask_server_to_forget_all(const Env& env) {
    const MemoryAnswer a =
        memory_call(env.port, load_local_api_key(env), "POST", "/admin/forget", json({{"all", true}}));
    if (a.reached && a.status == 200) return {ForgetOutcome::Cleared, a.status, false};
    if (!a.reached && !a.silent) return {ForgetOutcome::NotRunning, 0, false};
    return {ForgetOutcome::Failed, a.status, a.silent};
}

void warn_server_not_cleared(const ForgetStatus& server, Io& io) {
    if (server.silent) {
        *io.err << "tona cache: the running server did not answer /admin/forget in time; "
                   "conversations in memory were not cleared and may be written back.\n";
    } else {
        *io.err << "tona cache: the running server refused /admin/forget (HTTP " << server.status
                << "); conversations in memory were not cleared and may be written back.\n";
    }
}

void print_status(const fs::path& dir, const CacheStats& lb, const CacheStats& pc, size_t dirs, bool as_json, Io& io) {
    if (as_json) {
        *io.out << json({{"dir", dir.string()},
                         {"files", lb.files},
                         {"bytes", lb.bytes},
                         {"prompt_cache_files", pc.files},
                         {"prompt_cache_bytes", pc.bytes},
                         {"prompt_cache_dirs", dirs}})
                       .dump(2)
                << "\n";
        return;
    }
    *io.out << "Lookback cache: " << lb.files << " file" << (lb.files == 1 ? "" : "s") << " (" << lb.bytes
            << " bytes) in " << (dir.empty() ? "(unavailable)" : dir.string()) << "\n"
            << "Prompt cache: " << pc.files << " file" << (pc.files == 1 ? "" : "s") << " (" << readable_size(pc.bytes)
            << ")\n";
}

void print_cleared(const fs::path& dir, const CacheStats& lb, const CacheStats& pc, const ForgetStatus& server,
                   bool as_json, Io& io) {
    const bool cleared = server.outcome == ForgetOutcome::Cleared;
    if (as_json) {
        *io.out << json({{"dir", dir.string()},
                         {"removed_files", lb.files},
                         {"removed_bytes", lb.bytes},
                         {"removed_prompt_cache_files", pc.files},
                         {"removed_prompt_cache_bytes", pc.bytes},
                         {"server_forgot", cleared}})
                       .dump(2)
                << "\n";
        return;
    }
    *io.out << "Cleared Lookback cache: " << lb.files << " file" << (lb.files == 1 ? "" : "s") << " (" << lb.bytes
            << " bytes)\n"
            << "Cleared prompt cache: " << pc.files << " file" << (pc.files == 1 ? "" : "s") << " ("
            << readable_size(pc.bytes) << ")\n";
    if (cleared) *io.out << "The running server dropped the conversations it holds in memory too.\n";
}

}  // namespace

int run_cache(std::vector<std::string> args, const Env& env, Io& io) {
    const bool as_json = take_flag(args, "--json");
    if (args.size() != 1 || (args[0] != "clear" && args[0] != "status")) {
        return usage_error(*io.err, "cache", "expected clear or status");
    }
    const fs::path dir = tona::base::lookback_cache_dir();
    const std::vector<fs::path> dirs = prompt_cache_dirs(env);
    if (args[0] == "status") {
        print_status(dir, inspect_cache(dir), sweep_prompt_cache(dirs, false), dirs.size(), as_json, io);
        return kExitOk;
    }
    const ForgetStatus server = ask_server_to_forget_all(env);
    print_cleared(dir, clear_cache_dir(dir), sweep_prompt_cache(dirs, true), server, as_json, io);
    if (server.outcome == ForgetOutcome::Failed) {
        warn_server_not_cleared(server, io);
        return kExitFailed;
    }
    return kExitOk;
}

}  // namespace tona::client
