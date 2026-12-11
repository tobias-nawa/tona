// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona ocr <file> [--format markdown|text|json|doclang] [--out FILE] [--model ID] [--url URL]
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "client/commands/commands.h"

namespace tona::client {

std::optional<std::filesystem::path> find_parse_binary(const Env& env, const std::filesystem::path& self_exe = {});
int run_ocr(const std::vector<std::string>& args, const Env& env, Io& io);

}  // namespace tona::client
