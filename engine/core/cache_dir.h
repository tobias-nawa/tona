// The directory of the caches of Tona: $XDG_CACHE_HOME/tona, else ~/.cache/tona (or %LOCALAPPDATA%/tona on Windows);
// empty if none is known
#pragma once

#include <cstdlib>
#include <string>

namespace tona::backend {

inline std::string cache_dir() {
    const char* x = std::getenv("XDG_CACHE_HOME");
    if (x && *x) return std::string(x) + "/tona";
#ifdef _WIN32
    const char* local = std::getenv("LOCALAPPDATA");
    if (local && *local) return std::string(local) + "/tona";
    const char* prof = std::getenv("USERPROFILE");
    return prof && *prof ? std::string(prof) + "/.cache/tona" : std::string();
#else
    const char* home = std::getenv("HOME");
    return home && *home ? std::string(home) + "/.cache/tona" : std::string();
#endif
}

}  // namespace tona::backend
