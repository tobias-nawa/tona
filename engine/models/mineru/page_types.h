// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Types of the page-reading pipeline (issue #1552): the blocks of a page and the seam to the model. The block names and
// the data model follow mineru-vl-utils (OpenDataLab, Apache-2.0).
#pragma once

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tona::mineru {

// Interleaved 8-bit RGB, row-major, no padding.
struct Rgb {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;  // width * height * 3 bytes

    uint8_t* px(int x, int y) { return &data[(static_cast<size_t>(y) * width + x) * 3]; }
    const uint8_t* px(int x, int y) const { return &data[(static_cast<size_t>(y) * width + x) * 3]; }
};

inline constexpr int kAngleNone = -1;  // the layout answer carried no rotation tag

struct Block {
    std::string type;               // a name of mineru-vl-utils, such as "text", "table", "equation"
    double bbox[4] = {0, 0, 0, 0};  // x0, y0, x1, y1 as fractions of the page, 0..1
    int angle = kAngleNone;         // 0, 90, 180 or 270 degrees
    bool has_content = false;       // false: the block was not read (images, lists, ...)
    std::string content;
    bool merge_prev = false;  // text blocks only: continues the previous text block
};

// What reads one image: the model, or a replay of recorded answers in the tests. One call at a time.
class BlockReader {
public:
    virtual ~BlockReader() = default;
    // `prompt` is the text after the image ("\nLayout Detection:", "\nText Recognition:", ...). Returns the answer
    // text. Throws std::runtime_error when the model cannot answer.
    virtual std::string read(const Rgb& image, const std::string& prompt, int max_new_tokens) = 0;
    // One image and its prompt, for read_many
    struct Item {
        const Rgb* image;
        const char* prompt;
        int max_new_tokens;
    };
    // Reads independent items; the answers come back in the order of the items. A reader that runs several sequences
    // at once overrides this and batch_size(); the default reads one after the other, as read() does.
    virtual std::vector<std::string> read_many(const std::vector<Item>& items) {
        std::vector<std::string> out;
        out.reserve(items.size());
        for (const Item& it : items) out.push_back(read(*it.image, it.prompt, it.max_new_tokens));
        return out;
    }
    // How many items one read_many call takes at most (1: the reader has no batched path)
    virtual int batch_size() const { return 1; }
    // A new page starts (read_page calls it first); a reader that fell back to the CPU may try the card again
    virtual void begin_page() {}
    virtual void begin_page(const std::atomic<bool>* /*cancel*/) { begin_page(); }
    // A group of `calls_left` (this one included) read_many calls is about to start; ask batch_size() after it
    virtual void begin_region(int /*calls_left*/) {}
    // The flag that ends a running read early (read() then throws Cancelled); null clears it. Replays ignore it.
    virtual void set_cancel(const std::atomic<bool>* /*cancel*/) {}
    // Bytes of the attention cache the reader can grow to while it reads (0 when it keeps none); for the load log
    virtual uint64_t cache_bytes() const { return 0; }
};

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("reading was cancelled") {}
};

}  // namespace tona::mineru
