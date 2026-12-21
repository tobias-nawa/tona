// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// POST /v1/ocr: reads one page image into blocks and Markdown (issue #1552).
#pragma once

#include "server/server_context.h"

namespace tona::server {

// Registers POST /v1/ocr on ctx.svr. The model loads on the first request and never uses the chat slot, so the route
// exists on chat, audio-only and embedding servers alike.
void register_ocr_routes(ServerContext& ctx);

}  // namespace tona::server
