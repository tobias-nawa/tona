// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona cache clear|status [--json]: inspect or clear Lookback's local 0600 session summary cache (#74).
#include <algorithm>
#include <filesystem>
#include <ostream>
#include <string>
#include <vector>

#include "base/lookback_paths.h"
#include "client/commands/commands_internal.h"
#include "client/commands/help.h"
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
        if (!entry.is_regular_file(ec)) continue;
        const auto ext = entry.path().extension();
        if (ext != ".json" && ext != ".tmp") continue;
        st.files++;
        st.bytes += static_cast<size_t>(entry.file_size(ec));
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
        if (!entry.is_regular_file(ec)) continue;
        const auto ext = entry.path().extension();
        if (ext != ".json" && ext != ".tmp") continue;
        const size_t sz = static_cast<size_t>(entry.file_size(ec));
        std::error_code rm_ec;
        if (fs::remove(entry.path(), rm_ec) && !rm_ec) {
            removed.files++;
            removed.bytes += sz;
        }
    }
    return removed;
}

}  // namespace

int run_cache(std::vector<std::string> args, Io& io) {
    const bool as_json = take_flag(args, "--json");
    if (args.size() != 1 || (args[0] != "clear" && args[0] != "status")) {
        return usage_error(*io.err, "cache", "expected clear or status");
    }
    const fs::path dir = tona::base::lookback_cache_dir();
    if (args[0] == "status") {
        const CacheStats st = inspect_cache(dir);
        if (as_json) {
            *io.out << json({{"dir", dir.string()}, {"files", st.files}, {"bytes", st.bytes}}).dump(2) << "\n";
        } else {
            *io.out << "Lookback cache: " << st.files << " file" << (st.files == 1 ? "" : "s") << " (" << st.bytes
                    << " bytes) in " << (dir.empty() ? "(unavailable)" : dir.string()) << "\n";
        }
        return kExitOk;
    }
    const CacheStats removed = clear_cache_dir(dir);
    if (as_json) {
        *io.out
            << json({{"dir", dir.string()}, {"removed_files", removed.files}, {"removed_bytes", removed.bytes}}).dump(2)
            << "\n";
    } else {
        *io.out << "Cleared Lookback cache: " << removed.files << " file" << (removed.files == 1 ? "" : "s") << " ("
                << removed.bytes << " bytes)\n";
    }
    return kExitOk;
}

}  // namespace tona::client
