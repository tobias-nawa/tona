// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The pre-tokenizers of tokenizer.ggml.pre = "pixtral" (and "tekken": Mistral's Tekken vocabulary, used by Nemotron 3.5
// Bolt). Same contract as the other splitters of model/tokenizer.cpp: the length of every word in code points.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tona {

// The Tekken regex as Hugging Face tokenizers evaluates it (the model was trained with that tokenizer):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]* | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n/]*
//   | \s*[\r\n]+ | \s+(?!\S) | \s+
// llama.cpp b11822 writes the two classes as "letter or mark that is not a-z" and "... not A-Z", which differs from
// this only for a non-ASCII upper-case letter after a lower-case letter ("a\u00c9": one word there, two here). Where
// the two differ we follow Hugging Face; the case tables are tools/gen_case_tables.py's (Unicode 16).
std::vector<size_t> split_pixtral(const std::vector<uint32_t>& cpts);

// The GPT-4o regex of tokenizer.ggml.pre = "inkling2" (tokenizer.json of Inkling-2-Mini): the Tekken regex with
// \p{N}{1,3} for the digits and an optional (?i:'s|'t|'re|'ve|'m|'ll|'d) after each of the two word alternatives.
// Same case classes as split_pixtral, so the same note applies.
std::vector<size_t> split_gpt4o(const std::vector<uint32_t>& cpts);

}  // namespace tona
