// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What looks like a secret: the one rule Lookback uses before it keeps a value in the ledger, a summary, or on disk.
#pragma once

#include <string_view>

namespace tona::context {

// True when a name says its value is a secret (API_KEY, db_password, authToken, client-secret).
bool secret_name(std::string_view name);

// True when a value looks like a secret on its own: a known key prefix (sk-, ghp_, AKIA, xoxb-, eyJ..., a PEM block) or
// a long random-looking string of letters and digits.
bool secret_value(std::string_view value);

// True when the text holds a secret value, or a secret name assigned a value ("password = x", "token: ab12cd34").
bool contains_secret(std::string_view text);

}  // namespace tona::context
