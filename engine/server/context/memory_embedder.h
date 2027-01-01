// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lazy CPU embedding matcher for project memory: loads Qwen3-Embedding-0.6B on first call when present in models_dir.
#pragma once

#include <memory>
#include <string>

#include "context/memory/memory_semantic.h"

namespace tona::server {

// Returns a SemanticMatcher backed by a lazily loaded CPU Qwen3-Embedding-0.6B model from `models_dir`, or nullptr
// when disabled (TONA_MEMORY_EMBED=0), `models_dir` is empty, or no matching GGUF file is found.
std::shared_ptr<context::SemanticMatcher> make_memory_semantic_matcher(const std::string& models_dir);

}  // namespace tona::server
