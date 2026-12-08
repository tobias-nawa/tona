// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona licence` (without a model name): Tona's own MIT license and installed third-party licenses.
#pragma once

#include <string>

#include "client/env.h"

namespace tona::client {

// Returns Tona's MIT license summary and copyright plus the installed `tona-LICENSES.txt` contents (or, in a source
// checkout, `<repo>/LICENSE` and a pointer to `<repo>/docs/contribute/licenses.md`). `exe_path` defaults to the
// running executable when empty.
std::string app_licence_text(const Env& env, const std::string& exe_path = {});

}  // namespace tona::client
