// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/agents/agent_project.h"

#include "base/project_key.h"
#include "client/memory_api.h"

namespace tona::client {

namespace {

std::string project_name_of(const std::string& dir) {
    // ${PWD##*/}: everything after the last slash, so the root directory has no name; strip control chars so the
    // project name cannot inject HTTP headers (X-Tona-Project).
    const size_t slash = dir.find_last_of("/\\");
    const std::string raw = slash == std::string::npos ? dir : dir.substr(slash + 1);
    std::string clean;
    clean.reserve(raw.size());
    for (const char c : raw) {
        const auto uc = static_cast<unsigned char>(c);
        if (uc >= 0x20 && uc != 0x7f) clean.push_back(c);
    }
    return clean;
}

}  // namespace

void fill_project(AgentContext& c, int port, const std::string& api_key, const std::string& cwd) {
    c.project = project_name_of(cwd);
    const base::ProjectId id = base::project_identity(cwd);
    c.project_key = id.key;
    c.project_path = percent_encode(id.path);
    // The server lists the project from this first request on; asking it now tells the hint whether the memory is on
    const MemoryAnswer a = memory_call(port, api_key, "GET", "/tona/v1/memory/" + id.key, {}, 2);
    c.project_memory = a.reached && a.status == 200 && a.body.is_object() && a.body.value("enabled", false);
}

}  // namespace tona::client
