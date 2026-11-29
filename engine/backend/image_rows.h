// Rows of the vision encoder for the prefill. A prompt with images carries virtual token ids (vision/image_tokens.h)
// at the image rows; the embedding step of a backend replaces the table lookup of such an id with the row from here.
// An id from kVirtualIdBase on is never a vocabulary id: it must not reach the embedding table, and a backend that
// cannot read it fails instead of reading outside the table.
#pragma once

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

namespace tona::backend {

constexpr int32_t kVirtualIdBase = 0x40000000;
constexpr bool is_virtual_token(int32_t id) { return id >= kVirtualIdBase; }

struct ImageRows {
    int width = 0;                                   // floats per row: the hidden size of the language model
    std::function<const float*(int32_t id)> lookup;  // row of a virtual id; nullptr: the id is not registered
};

// The row for id, or throws: a virtual id the request did not register (or a backend without image rows) is a bug
inline const float* image_row(const ImageRows* rows, int32_t id) {
    const float* r = rows && rows->lookup ? rows->lookup(id) : nullptr;
    if (!r) throw std::runtime_error("image row " + std::to_string(id) + " is not available");
    return r;
}

}  // namespace tona::backend
