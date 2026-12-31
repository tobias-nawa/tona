// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// JSON Schema compilation entry point, separated from json_schema.h so runtime headers do not pull nlohmann/json.hpp.
#pragma once

#include <memory>

#include "server/schema/json_schema.h"
#include "third_party/nlohmann/json.hpp"

namespace tona::server::schema {

// Ordered: the keys of a schema stay in the order the request declares them, and so do the keys of the answer.
using json = nlohmann::ordered_json;

// Compiles and validates a JSON Schema object. Throws std::invalid_argument on malformed or unsupported schemas.
std::shared_ptr<const CompiledSchema> compile_json_schema(const json& schema);

}  // namespace tona::server::schema
