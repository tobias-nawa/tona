// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// /tona/v1/memory/*: the project memory for the app and `tona memory` (#1642). Same authentication and tenant as
// /tona/v1/context/ledger. The two clients are views of this one API; neither reads the files.
#pragma once

#include "server/server_context.h"

namespace tona::server {

void register_memory_routes(ServerContext& ctx);

}  // namespace tona::server
