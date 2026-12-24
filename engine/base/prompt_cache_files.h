// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What marks a file of the SSD prompt cache as ours: its extension and the first four bytes (#1644). The server writes
// and reads these files; `tona cache clear` removes only files that have both, so nothing else in a shared folder goes.
#pragma once

#include <cstdint>

namespace tona::base {

inline constexpr uint32_t kPromptCacheMagic =
    0x43504549;  // "IEPC": value from before the rename to Tona, kept on purpose
inline constexpr uint32_t kPromptSegmentMagic = 0x53475049;  // "IPGS": shared KV + pool prefix segment file
inline constexpr const char* kPromptCacheExt = ".bin";       // a checkpoint of a conversation
inline constexpr const char* kPromptSegmentExt = ".seg";     // a shared prefix segment

}  // namespace tona::base
