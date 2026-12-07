// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// OpenAI-compatible POST /v1/audio/transcriptions route (issue #47).
#pragma once

#include "server/server_context.h"

namespace tona::server {

// Registers POST /v1/audio/transcriptions on ctx.svr without touching the LLM inference path.
void register_audio_routes(ServerContext& ctx);

}  // namespace tona::server
