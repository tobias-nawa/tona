// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How much two project memory statements share (#1637): the hashed words of a text and their overlap.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "context/memory/memory_types.h"

namespace tona::context {

// The distinct words of a text, any script, as sorted hashes
std::vector<uint64_t> word_bag(const std::string& text);

// Words in both over words in either; 0 when one text has no words or both have fewer than three
double bag_overlap(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b);
double word_overlap(const std::string& a, const std::string& b);

// The words of an entry, read again only when its text changed
const std::vector<uint64_t>& words_of(const MemoryEntry& e);

}  // namespace tona::context
