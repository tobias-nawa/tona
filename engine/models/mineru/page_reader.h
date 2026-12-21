// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two-pass reading of one page image: layout detection on a 1036 x 1036 view, then recognition of each text, table and
// equation block from a crop of the full-resolution page. Port of MinerUClient.two_step_extract of mineru-vl-utils
// (OpenDataLab, Apache-2.0), without image analysis (images and charts are located, not described).
#pragma once

#include <atomic>
#include <string>
#include <vector>

#include "models/mineru/page_types.h"

namespace tona::mineru {

// Sampling of the transformers backend our evaluation measured: greedy, no_repeat_ngram_size 100, no presence or
// frequency penalty. mineru-vl-utils sets presence 1.0 and frequency 0.005 (table) or 0.05 (other blocks) for its
// llama.cpp and vLLM backends only; the transformers backend ignores them, so the measured quality (CER 1.0%) was
// reached without them and they are not used here.
inline constexpr int kNoRepeatNgramSize = 100;
// Layout view of the first pass (layout_image_size of MinerUClient)
inline constexpr int kLayoutViewSize = 1036;
// New tokens per answer. The model context is 8192 tokens; the layout view takes 1369 image tokens (1036 / 28, squared)
// and a dense page has some 100 blocks of ~15 tokens, so 4096 leaves room for a long table or a long paragraph.
inline constexpr int kMaxNewTokens = 4096;

inline constexpr const char* kLayoutPrompt = "\nLayout Detection:";
inline constexpr const char* kTablePrompt = "\nTable Recognition:";
inline constexpr const char* kEquationPrompt = "\nFormula Recognition:";
inline constexpr const char* kTextPrompt = "\nText Recognition:";

struct PageReading {
    int width = 0, height = 0;
    std::vector<Block> blocks;  // reading order, post-processed
    std::string markdown;
};

// Reads one page. `cancel` is polled between model calls; Cancelled is thrown when it is true. Exceptions of the
// reader (std::runtime_error) pass through.
PageReading read_page(const Rgb& page, BlockReader& reader, const std::atomic<bool>* cancel = nullptr);

// The blocks the second pass reads: everything except lists, equation blocks, image blocks, images and charts.
bool is_read_type(const std::string& type);

// The prompt of the second pass for a block type.
const char* prompt_for(const std::string& type);

}  // namespace tona::mineru
