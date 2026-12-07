// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Warm-up after the load, before the server reports ready: one short prompt and a few tokens through the full path.
// The first request of a server start runs its 2K prefill at about 1,200 tok/s, the same request after any earlier one
// at about 1,430 (+18.5 %, 12 of 12 starts against 1 of 12; research/measurements/2026-12-01-coder-prefill-states.md):
// a one-time initialisation that a request would otherwise pay. The warm-up conversation is discarded afterwards
// (position 0, nothing stashed, nothing a real prompt could continue): the first request starts from the state of an
// unused server. TONA_WARMUP=0 turns it off.
#pragma once

#include <string>

#include "gguf/tokenizer.h"
#include "server/generator.h"

namespace tona::server {

// A fixed code-like text of about 350 tokens, no special-token markers: what the measured warm-up used
std::string warm_up_text();

// TONA_WARMUP=0/1 decides; unset: on for the HIP backends (the only one measured), off elsewhere
bool warm_up_enabled(const std::string& backend);

// Prefill of warm_up_text() and 8 decoded tokens. Returns the seconds it took; 0 when off or when it failed (the
// generator is then recovered and the server starts as without it)
double warm_up(Generator& gen, const Tokenizer& tok, const std::string& backend);

}  // namespace tona::server
