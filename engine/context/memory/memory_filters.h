// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What project memory never keeps: values that look like secrets, hidden characters, text that is too long. One place,
// used by the store (every way in) and by the extraction gate.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace tona::context {

// Limits of one entry and of one project file. Protective limits, not hardware. A rule is a sentence or two: the
// longest labeled sentence has 109 characters (engine/context/tests/data), so 400 leaves almost four times the room and
// still refuses a paste.
inline constexpr size_t kMemoryMaxTextChars = 400;
inline constexpr size_t kMemoryMaxTextBytes = 4 * kMemoryMaxTextChars;  // UTF-8 has at most 4 bytes per character
// Entries per project: the notes shown take 2% of the window (memory_budget_tokens), so the 100-token entries of the
// largest windows (1M tokens: 20,000 tokens, 200 entries) never show more than this; the rest would only be stored.
inline constexpr size_t kMemoryMaxEntries = 500;
// Noted entries are cheap to make, so there are few: a fifth of the entries; past this the oldest noted one goes.
inline constexpr size_t kMemoryMaxNoted = kMemoryMaxEntries / 5;
// The other fields of one entry as JSON (keys, id, kind, date, session hash, strength, status, ids), measured with
// every field filled in test_memory_store, rounded up
inline constexpr size_t kMemoryEntryOverheadBytes = 512;
// Hashes of erased texts that a project keeps, and one hash as JSON (hex digits, quotes, comma)
inline constexpr size_t kMemoryMaxErased =
    2 * kMemoryMaxEntries;  // a forgotten text is kept as long as it could return
inline constexpr size_t kMemoryErasedJsonBytes = 80;
inline constexpr size_t kMemoryFileHeaderBytes = 4096;  // name, path, salt, flags
// The largest file a project can need: every entry at its longest, with the text it replaced (an edit keeps it), plus
// the erased hashes. A file over this is not written.
inline constexpr size_t kMemoryMaxFileBytes =
    kMemoryMaxEntries * (2 * kMemoryMaxTextBytes + kMemoryEntryOverheadBytes) +
    kMemoryMaxErased * kMemoryErasedJsonBytes + kMemoryFileHeaderBytes;
// A project name and a path as the client sends them; a path is cut to the length of an entry. Protective.
inline constexpr size_t kMemoryMaxName = 120;
inline constexpr size_t kMemoryMaxPath = kMemoryMaxTextChars;

// True when the text is longer than the limit: counted in characters, so that Japanese or Russian text is not
// refused earlier than Latin text, and never cut.
bool text_too_long(std::string_view text);

// Characters (code points) of UTF-8 text: the unit for limits, so that a script of three-byte characters gets the same
// room as Latin text.
size_t utf8_length(std::string_view text);

// True when the text carries a character that is invisible or changes how text reads: zero-width and bidirectional
// controls, Unicode tag characters, variation selectors other than the emoji ones, C0 and C1 controls except newline
// and tab, and invalid UTF-8.
bool has_hidden_chars(std::string_view text);

// True when the text holds a value that looks like a secret: the one filter of the session ledger (context/secrets.h).
bool memory_text_has_secret(std::string_view text);

// Text of a folder name or path from a header: no control characters, at most `max_bytes`, cut at a UTF-8 boundary.
// Empty when the text holds hidden characters.
std::string clean_label(std::string_view text, size_t max_bytes);

// Trimmed, runs of blanks collapsed to one space, newlines kept as one space.
std::string squeeze_blanks(std::string_view text);

}  // namespace tona::context
