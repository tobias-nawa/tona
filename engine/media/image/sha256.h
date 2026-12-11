// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Forwarding aliases to the shared SHA-256 implementation in engine/base/sha256.h.
#pragma once

#include "base/sha256.h"

namespace tona::vision {

using Digest = tona::Sha256Digest;
using tona::Sha256;
using tona::sha256;
using tona::sha256_hex;

}  // namespace tona::vision
