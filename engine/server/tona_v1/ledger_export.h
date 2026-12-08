// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Read-only JSON export of Lookback v2 session ledgers for GET /tona/v1/context/ledger (#69, #113).
#pragma once

#include <string_view>

#include "models/chat/chat.h"
#include "server/context/context_hook.h"

namespace tona::server {

// Exports active Lookback v2 session ledgers (and optionally persisted 0600 session files) in Tona API v1 JSON shape.
// When status_filter is non-empty ("active", "superseded", "resolved"), includes only entries matching that status.
json export_ledger_json(const ContextHook* hook, bool include_persisted = false, std::string_view status_filter = {});

}  // namespace tona::server
