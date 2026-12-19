// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/agents/agent_folder.h"

#include <cctype>
#include <filesystem>
#include <ostream>

#include "client/agents/agent.h"
#include "client/commands/commands.h"

namespace fs = std::filesystem;

namespace tona::client {

bool looks_like_path(const std::string& arg) {
    if (arg.empty() || arg.starts_with('-') || arg.find_first_of(" \t\n") != std::string::npos) return false;
    const bool drive =
        arg.size() >= 3 && std::isalpha((unsigned char)arg[0]) && arg[1] == ':' && (arg[2] == '\\' || arg[2] == '/');
    if (drive || arg.starts_with('~') || arg.starts_with('.')) return true;
    const size_t sep = arg.find_first_of("/\\");
    if (sep == std::string::npos) return false;
    return sep > 0 || arg.find_first_of("/\\", 1) != std::string::npos;
}

int folder_error(const std::string& arg, std::ostream& err, const std::string& agent) {
    if (!looks_like_path(arg)) return -1;
    std::error_code ec;
    if (fs::is_directory(arg, ec)) return -1;
    err << "tona " << agent << ": "
        << (fs::exists(arg, ec) ? arg + " is a file, give the project folder" : "no such folder: " + arg) << "\n"
        << agent_usage(agent);
    return kExitUsage;
}

int first_argument(const std::string& agent, const std::string& arg, std::ostream& out, std::ostream& err) {
    if (arg == "--help" || arg == "-h") return out << agent_usage(agent), 0;
    return folder_error(arg, err, agent);
}

}  // namespace tona::client
