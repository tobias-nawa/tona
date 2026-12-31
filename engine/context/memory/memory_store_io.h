// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The file format of a project (#1642): one JSON document per tenant and project.
#pragma once

#include <cstdint>
#include <string>

#include "context/memory/memory_types.h"

namespace tona::context {

inline constexpr int kSchemaVersion = 1;

// 16 lower-case hex digits
std::string hex16(uint64_t v);
std::string project_to_json(uint64_t tenant, const MemoryProject& p);
// False when the text is no project file, has another version, or belongs to another tenant or key
bool project_from_json(const std::string& raw, uint64_t tenant, const std::string& key, MemoryProject& out);

}  // namespace tona::context
