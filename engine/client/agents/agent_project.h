// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The project an agent starts in, for project memory (#1642): its key, its path for the headers, and whether the
// memory is on for it. The launcher sends the key with every request.
#pragma once

#include <string>

#include "client/agents/agent.h"

namespace tona::client {

// Fills the project fields of `c` for the folder `cwd`. `memory_on` says whether the server has the memory on for it
// (false when the server does not answer or does not know the route).
void fill_project(AgentContext& c, int port, const std::string& api_key, const std::string& cwd);

}  // namespace tona::client
