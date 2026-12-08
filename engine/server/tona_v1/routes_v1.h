// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tona API v1 routes: /tona/v1/status, /tona/v1/capabilities, /tona/v1/models/*, /tona/v1/scheduler/yield,
// /tona/v1/jobs/*, and /tona/v1/context/ledger (#69).
#pragma once

#include "server/server_context.h"

namespace tona::server {

// Registers all /tona/v1/* endpoints onto ctx.svr while preserving backward compatibility with /status, /admin/*,
// and /v1/*.
void register_tona_v1_routes(ServerContext& ctx);

}  // namespace tona::server
