// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The tag of a chat: a 64-bit hash of the chat's id as the client names it (X-Tona-Chat, or the session header). It
// marks what Lookback and the project memory stored for the chat, so deleting the chat can find it again. The id
// itself is never stored (#1644).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "context/text.h"

namespace tona::context {

// A seed of its own keeps the tag apart from the hashes of sessions and messages
inline constexpr uint64_t kChatTagSeed = 0x7a3c5e91b4d60f28ULL;

// 0 means "no tag": an empty id has none
inline uint64_t chat_tag_of(std::string_view id) { return id.empty() ? 0 : hash64(id, kChatTagSeed) | 1ULL; }

inline std::string chat_tag_hex(uint64_t tag) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; i--, tag >>= 4) out[static_cast<size_t>(i)] = kDigits[tag & 0xf];
    return out;
}

}  // namespace tona::context
